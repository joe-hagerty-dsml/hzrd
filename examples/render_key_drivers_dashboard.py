"""Key Drivers + Uncertainty dashboard for every hazard.

For each hazard the dashboard surfaces:

  1. **Tornado plot** of elasticities ( ∂H/∂x · x/H ) ranked by magnitude —
     the headline ranking of "what's driving this hazard the most".
  2. **Response curves** for the top-3 drivers — H sweeping across each
     parameter's full physical range (catches non-monotonic responses and
     regime changes a single derivative would miss).
  3. **Response surface** for the top-2 drivers — 2D contour of H over the
     (top-1, top-2) plane, exposing interaction effects.
  4. **Monte-Carlo UQ violin** — output distribution under per-parameter
     log-normal perturbations, with the variance-share donut decomposing
     which parameter explains how much of the output uncertainty.
  5. Per-hazard **driver table** (the underlying numbers for every figure).

The dashboard also includes a **cross-hazard elasticity heatmap** so the
user can see at a glance "this parameter shows up as a key driver across N
different hazards" — useful for prioritising where to wire in real data
first.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from hazard_platform.sensitivity import (
    ALL_MANIFESTS,
    KeyDriverAnalysis,
    KeyDriverConfig,
    UQConfig,
    build_cross_hazard_matrix,
    monte_carlo,
    response_curves_for_top_drivers,
    response_surface,
    summarize,
    variance_shares,
    viz,
)

# Reuse the runner registry + small grid synth helpers.
sys.path.insert(0, str(Path(__file__).parent))
from generate_all_hazards import (
    HAZARDS,
    _chem_frame,
    _corrosion_support,
    _drought_support,
    _flood_support,
    _frost_heave_support,
    _galloping_support,
    _salt_spray_support,
    _soil_support,
    _thermal_sag_support,
    _wet_dry_support,
    _wind_fatigue_support,
    _wind_support,
    build_h3_grid,
    synthesize_met,
)

from hazard_platform.hazards.corrosion.pipeline import CorrosionHazardPipeline
from hazard_platform.hazards.drought.pipeline import DroughtHazardPipeline
from hazard_platform.hazards.flood.pipeline import FloodHazardPipeline
from hazard_platform.hazards.frost_heave.pipeline import FrostHeaveHazardPipeline
from hazard_platform.hazards.galloping.pipeline import GallopingHazardPipeline
from hazard_platform.hazards.ice.pipeline import IceHazardPipeline
from hazard_platform.hazards.salt_spray.pipeline import SaltSprayHazardPipeline
from hazard_platform.hazards.snow.pipeline import SnowHazardPipeline
from hazard_platform.hazards.soil.pipeline import SoilHazardPipeline
from hazard_platform.hazards.thermal.pipeline import ThermalHazardPipeline
from hazard_platform.hazards.thermal_sag.pipeline import ThermalSagHazardPipeline
from hazard_platform.hazards.wet_dry.pipeline import WetDryHazardPipeline
from hazard_platform.hazards.wind.pipeline import WindHazardPipeline
from hazard_platform.hazards.wind_fatigue.pipeline import WindFatigueHazardPipeline

OUT = Path(__file__).parent / "demo_outputs" / "key_drivers_dashboard"


# ---------------------------------------------------------------------------
# Per-hazard runner + matching support frame
# ---------------------------------------------------------------------------
def _resolve_manifest_aliases(met: pd.DataFrame) -> pd.DataFrame:
    """Translate manifest column names into the ones the pipelines read.

    A manifest parameter is only a real driver if perturbing it reaches the
    pipeline. ``KeyDriverAnalysis`` *skips* a parameter whose column is
    missing, so a name mismatch shows up as a silently absent driver rather
    than an error - which is exactly how these went unnoticed.

    Two mismatches need bridging here:

    ``temperature_c``
        Galloping's manifest drives MEAN air temperature, because that is
        what its analytical model is written in. The pipeline reads
        ``temperature_min_c`` / ``temperature_max_c``, so a perturbation has
        to be pushed into both while preserving the diurnal half-range.

    ``relative_humidity_pct``
        Flood, Frost Heave, Wet-Dry and Salt Spray read this name, while the
        canonical silver column - and what ``synthesize_met`` produces - is
        ``relative_humidity_mean_pct``. Both names are carried here so the
        driver is live either way. NOTE that this bridge is a dashboard
        convenience masking a real defect: because nothing supplies
        ``relative_humidity_pct`` in ``orchestration.state_runner``, those
        four hazards fall back to a constant 75% humidity in production runs.
    """
    out = met.copy()
    if "relative_humidity_mean_pct" in out.columns:
        out["relative_humidity_pct"] = out["relative_humidity_mean_pct"]
    if "temperature_min_c" in out.columns and "temperature_max_c" in out.columns:
        out["temperature_c"] = (
            out["temperature_min_c"] + out["temperature_max_c"]
        ) / 2.0
    return out


def _apply_mean_temperature(met: pd.DataFrame) -> pd.DataFrame:
    """Push a perturbed mean temperature back into min/max, keeping the range."""
    if "temperature_c" not in met.columns:
        return met
    out = met.copy()
    half = (out["temperature_max_c"] - out["temperature_min_c"]) / 2.0
    out["temperature_min_c"] = out["temperature_c"] - half
    out["temperature_max_c"] = out["temperature_c"] + half
    return out


def _synthetic_ice_gold(met: pd.DataFrame, support: pd.DataFrame) -> pd.DataFrame:
    """Ice gold built from the manifest's ``ice_load_index``.

    Galloping consumes the Ice hazard's gold, but the manifest exposes the
    ice load as a *support* parameter - so the sweep has to drive it. Running
    the real Ice pipeline here would leave that parameter inert, which is the
    opposite of what a driver dashboard is for.
    """
    load = dict(zip(support["h3_index_res9"], support["ice_load_index"]))
    ice = met[["h3_index_res9", "date"]].copy()
    ice["cumulative_icing_exposure_3d"] = (
        ice["h3_index_res9"].map(load).astype(float)
    )
    return ice


# Manifest parameters declared with source "chem" are routed onto the SUPPORT
# frame by `sensitivity.drivers`, so a runner that builds its own chemistry
# frame silently ignores them. Corrosion's chloride and sulfur drivers were
# absent from its ranking for exactly that reason - and chloride is the
# headline corrosion driver, so the ranking was not just incomplete but
# misleading. These columns are carried on the support frame and copied onto
# the chemistry frame, which makes the perturbation land.
_CHEM_DRIVER_COLUMNS = ("chloride_total_mg_m2_day", "sulfur_dry_mg_m2_day")


def _chem_frame_from_support(met: pd.DataFrame, support: pd.DataFrame) -> pd.DataFrame:
    """Chemistry frame with any driver columns taken from ``support``."""
    chem = _chem_frame(met)
    for col in _CHEM_DRIVER_COLUMNS:
        if col in support.columns:
            per_cell = dict(zip(support["h3_index_res9"], support[col]))
            chem[col] = chem["h3_index_res9"].map(per_cell).astype(float)
    return chem


def _corrosion_support_with_chem(grid: pd.DataFrame) -> pd.DataFrame:
    """Corrosion support plus the chemistry columns its manifest drives."""
    support = _corrosion_support(grid)
    support["chloride_total_mg_m2_day"] = 3.0
    support["sulfur_dry_mg_m2_day"] = 0.5
    return support


def _bind(
    pipeline_cls, support_builder, *, with_chem: bool = False,
    mean_temp: bool = False,
) -> tuple:
    def _runner(met: pd.DataFrame, support: pd.DataFrame) -> pd.DataFrame:
        frame = _apply_mean_temperature(met) if mean_temp else met
        if with_chem:
            chem = _chem_frame_from_support(frame, support)
            return pipeline_cls().run(frame, chem, support)
        return pipeline_cls().run(frame, support)
    return _runner, support_builder


def _bind_wind_gold(
    pipeline_cls, support_builder, *, mean_temp: bool = False,
) -> tuple:
    """For hazards that consume the Wind gold.

    The gold is passed as ``None`` so the pipeline takes its documented met
    fallback. That is deliberate: every wind parameter in these manifests is
    a *met* parameter, so routing wind through a parent gold would make the
    sweep perturb a column the pipeline then overwrites.
    """
    def _runner(met: pd.DataFrame, support: pd.DataFrame) -> pd.DataFrame:
        frame = _apply_mean_temperature(met) if mean_temp else met
        return pipeline_cls().run(frame, support, None)
    return _runner, support_builder


def _galloping_runner(met: pd.DataFrame, support: pd.DataFrame) -> pd.DataFrame:
    frame = _apply_mean_temperature(met)
    return GallopingHazardPipeline().run(
        frame, support, None, _synthetic_ice_gold(frame, support),
    )


def _galloping_support_with_ice(grid: pd.DataFrame) -> pd.DataFrame:
    """Galloping support plus the ice-load column its manifest drives."""
    support = _galloping_support(grid)
    support["ice_load_index"] = 2.0
    return support


# Fourteen of the sixteen hazards. Snow Shedding and Line Slap are absent
# for a measured reason, not an oversight: their precursor builders
# synthesize their own forcing from the domain mock instead of consuming a
# met frame, so a met perturbation cannot reach them at all - and one run of
# either pipeline over a short range takes minutes, against the hundreds of
# runs a sweep needs (9 points x 3 curves, a 2-D surface, 30 Monte-Carlo
# draws, Sobol and structural ensembles on top).
RUNNERS: dict[str, tuple] = {
    "wind":         _bind(WindHazardPipeline, _wind_support),
    "drought":      _bind(DroughtHazardPipeline, _drought_support),
    "ice":          _bind(IceHazardPipeline, lambda g: g.copy()),
    "snow":         _bind(SnowHazardPipeline, lambda g: g.copy()),
    "soil":         _bind(SoilHazardPipeline, _soil_support),
    "thermal":      _bind(ThermalHazardPipeline, lambda g: g.copy()),
    "corrosion":    _bind(
        CorrosionHazardPipeline, _corrosion_support_with_chem, with_chem=True,
    ),
    "flood":        _bind(FloodHazardPipeline, _flood_support),
    "frost_heave":  _bind(FrostHeaveHazardPipeline, _frost_heave_support),
    "wet_dry":      _bind(WetDryHazardPipeline, _wet_dry_support),
    "salt_spray":   _bind_wind_gold(SaltSprayHazardPipeline, _salt_spray_support),
    "wind_fatigue": _bind_wind_gold(
        WindFatigueHazardPipeline, _wind_fatigue_support, mean_temp=True,
    ),
    "thermal_sag":  _bind_wind_gold(ThermalSagHazardPipeline, _thermal_sag_support),
    "galloping":    (_galloping_runner, _galloping_support_with_ice),
}


# ---------------------------------------------------------------------------
# Dashboard rendering
# ---------------------------------------------------------------------------
def _row(*figs) -> str:
    """Render a row of figures as side-by-side divs."""
    cells = "".join(
        f'<div class="cell">{fig.to_html(full_html=False, include_plotlyjs=False)}</div>'
        for fig in figs
    )
    return f'<div class="row">{cells}</div>'


def render_hazard_page(spec, sens_df, baseline_H, curves, surface, mc, shares, out_path: Path) -> None:
    tornado = viz.tornado_plot(
        sens_df, title=f"{spec.label} — Key drivers (tornado)",
    )
    curve_fig = viz.response_curve_plot(
        curves, baseline_H=baseline_H,
        title=f"{spec.label} — response curves (top 3 drivers)",
    )
    surface_fig = viz.response_surface_plot(
        surface, color_scale=spec.color_scale,
        title=f"{spec.label} — H over the top-2 drivers (2D response surface)",
    )
    violin = viz.uq_violin(
        mc, baseline_H=baseline_H,
        title=f"{spec.label} — Monte-Carlo H distribution (50 samples)",
    )
    donut = viz.variance_share_donut(
        shares, title=f"{spec.label} — variance share by parameter",
    )

    # Per-hazard driver table
    table = sens_df[
        ["parameter", "source", "units", "baseline", "step",
         "dH_dx", "elasticity", "share_pct"]
    ].copy()
    table_html = table.round(4).to_html(
        index=False, classes="dt", border=0, justify="left",
    )

    sections = [
        ("Tornado — key drivers ranked by elasticity", _row(tornado)),
        ("Response curves — H vs each top driver", _row(curve_fig)),
        ("Response surface — H vs top-2 drivers", _row(surface_fig)),
        ("UQ — output distribution + variance share", _row(violin, donut)),
        ("Driver table — full numerical sensitivities", table_html),
    ]
    section_html = "\n".join(
        f'<section><h2>{title}</h2>{body}</section>' for title, body in sections
    )

    out_path.write_text(f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Key Drivers · {spec.label}</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
body {{ font-family: -apple-system, system-ui, sans-serif; max-width: 1280px;
       margin: 1em auto; padding: 0 1em; color: #1a1a1a; }}
h1 {{ border-bottom: 2px solid #444; padding-bottom: .25em; }}
h2 {{ color: #2b5797; margin-top: 1.6em; }}
section {{ margin-bottom: 2em; padding-bottom: 1em; border-bottom: 1px solid #eee; }}
.row {{ display: flex; flex-wrap: wrap; gap: 1em; }}
.cell {{ flex: 1 1 480px; }}
nav {{ background: #f5f7fa; padding: .8em 1em; border-radius: 6px;
       margin-bottom: 1em; }}
nav a {{ color: #2b5797; margin-right: 1em; text-decoration: none; }}
nav a:hover {{ text-decoration: underline; }}
table.dt {{ border-collapse: collapse; font-family: ui-monospace, monospace;
            font-size: .92em; margin-top: .5em; }}
table.dt th, table.dt td {{ padding: .25em .8em; border-bottom: 1px solid #eee; }}
table.dt th {{ background: #f5f7fa; text-align: left; }}
.note {{ color: #666; font-size: .9em; }}
</style></head><body>
<nav><a href="index.html">← Key Drivers dashboard</a></nav>
<h1>{spec.label} · Key Drivers + UQ</h1>
<p class="note">Baseline aggregated H = <b>{baseline_H:.4f}</b>.
Elasticity = (x/H) · ∂H/∂x ; share = |elasticity| / Σ|elasticity| × 100 %.
UQ samples each parameter from a log-normal multiplier with σ = 10 % around its baseline.</p>
<p class="note"><b>Reading a zero elasticity.</b> A parameter can reach the
index only through a <i>domain-wide min-max normalization</i>, and min-max is
invariant to an additive shift &mdash; so perturbing that whole column leaves
every normalized value unchanged and the elasticity is exactly 0. Corrosion&rsquo;s
chloride and sulfur loadings are the clearest case. It does not mean the
parameter is irrelevant: it means it moves the <i>relative ranking</i> between
cells rather than the domain-mean H this analysis measures.</p>
{section_html}
</body></html>
""")


def render_dashboard_index(out_dir: Path, per_hazard_sens: dict, peaks: dict) -> Path:
    long_df = build_cross_hazard_matrix(per_hazard_sens)
    heatmap = viz.cross_hazard_heatmap(
        long_df, value="elasticity",
        title="Cross-hazard elasticity heatmap (RdBu, centred at 0)",
        height=560,
    )
    share_heatmap = viz.cross_hazard_heatmap(
        long_df, value="share_pct",
        title="Cross-hazard variance-share heatmap (%)",
        height=560,
    )

    cards = []
    for spec in HAZARDS:
        if spec.key not in per_hazard_sens:
            continue
        df = per_hazard_sens[spec.key]
        top = df.iloc[0] if not df.empty else None
        line = f"{top['parameter']} ({top['source']}) · elasticity {top['elasticity']:.2f}" if top is not None else "—"
        cards.append(
            f'<a class="card" href="{spec.key}.html">'
            f'<div class="ck">{spec.label}</div>'
            f'<div class="cv">baseline H = {peaks[spec.key]:.3f}</div>'
            f'<div class="cm">top driver: {line}</div>'
            f'</a>'
        )

    p = out_dir / "index.html"
    p.write_text(f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>hzrd · Key Drivers dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
body {{ font-family: -apple-system, system-ui, sans-serif; max-width: 1280px;
       margin: 1em auto; padding: 0 1em; color: #1a1a1a; }}
h1 {{ border-bottom: 2px solid #444; padding-bottom: .35em; }}
h2 {{ color: #2b5797; margin-top: 1.6em; }}
.lead {{ background: #f5f7fa; padding: 1em 1.25em; border-left: 4px solid #2b5797;
         margin: 1em 0 2em; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
         gap: 1em; margin: 1em 0; }}
.card {{ display: block; padding: 1em; border-radius: 8px;
         background: #fff; border: 1px solid #ddd; text-decoration: none;
         color: inherit; transition: box-shadow .15s; }}
.card:hover {{ box-shadow: 0 2px 12px rgba(0,0,0,.08); border-color: #2b5797; }}
.ck {{ font-size: 1.1em; font-weight: 600; color: #2b5797; }}
.cv {{ font-family: ui-monospace, monospace; color: #555; margin: .35em 0; }}
.cm {{ font-size: .9em; color: #444; }}
section {{ margin-bottom: 2em; }}
.row {{ display: flex; gap: 1em; }}
.cell {{ flex: 1; }}
.note {{ color: #666; font-size: .9em; }}
</style></head><body>
<h1>Key Drivers · Uncertainty · Foundation interplay</h1>
<div class="lead">
  <p>Per-hazard partial derivatives ∂H/∂x and elasticities for every parameter
  the hazard pipelines consume, plus Monte-Carlo uncertainty propagation showing
  how foundation-engine output uncertainty translates to hazard output
  uncertainty. Every sensitivity flows through the production foundation
  engines (terrain, climatology, hydrology, energy balance, moisture, phase,
  soil state), so the elasticities are <em>end-to-end input → foundation →
  hazard</em> readings, not just hazard-only sensitivities.</p>
</div>
<section>
  <h2>Cross-hazard elasticity heatmap</h2>
  {heatmap.to_html(full_html=False, include_plotlyjs=False)}
</section>
<section>
  <h2>Cross-hazard variance share</h2>
  {share_heatmap.to_html(full_html=False, include_plotlyjs=False)}
</section>
<section>
  <h2>Per-hazard pages</h2>
  <div class="grid">{"".join(cards)}</div>
</section>
<p class="note">Each per-hazard page contains: tornado of elasticities,
1D response curves for top-3 drivers, 2D response surface over top-2,
Monte-Carlo UQ violin + variance-share donut, and the underlying driver
table. Grid: 25 cells × 14 winter days, synthetic gridMET-shape met.</p>
<p class="note"><b>Coverage: 14 of the 16 hazard models.</b> Snow Shedding and
Line Slap are absent because their precursor builders synthesize their own
forcing instead of consuming a met frame &mdash; a met perturbation cannot reach
them &mdash; and one pipeline run takes minutes against the hundreds a sweep
needs.</p>
</body></html>
""")
    return p


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    print("Building tiny grid + 14-day winter met for the sensitivity sweep...")
    grid = build_h3_grid(25)
    met = _resolve_manifest_aliases(synthesize_met(grid, n_days=14))
    print(f"  -> {len(grid)} cells × 14 days = {len(met):,} met rows")

    per_hazard_sens: dict[str, pd.DataFrame] = {}
    peaks: dict[str, float] = {}

    for spec in HAZARDS:
        if spec.key not in RUNNERS:
            continue
        runner, sup_builder = RUNNERS[spec.key]
        support = sup_builder(grid)
        manifest = ALL_MANIFESTS[spec.key]

        print(f"\n=== {spec.label} ===")
        # 1) Key-driver sensitivities + elasticities
        sens, H0 = KeyDriverAnalysis(
            manifest, runner, KeyDriverConfig(perturbation_frac=0.05),
        ).run(met, support)
        per_hazard_sens[spec.key] = sens
        peaks[spec.key] = H0

        if sens.empty:
            print(f"  no drivers active for {spec.label}; skipping page")
            continue
        top = sens.iloc[0]
        print(f"  baseline H = {H0:.4f}; top driver: {top['parameter']} "
              f"(elasticity {top['elasticity']:.3f})")

        # 2) Response curves for top-3
        print("  response curves (top 3 drivers)...")
        curves = response_curves_for_top_drivers(
            manifest, sens, runner, met, support, top_k=3, n_points=9,
        )

        # 3) Response surface over top-2 drivers (if at least 2 active drivers)
        print("  response surface (top 2 drivers)...")
        by_name = {p.name: p for p in manifest.parameters}
        active = [by_name[r["parameter"]] for _, r in sens.head(2).iterrows()
                  if r["parameter"] in by_name]
        surface = (
            response_surface(active[0], active[1], runner, manifest.output_col,
                             met, support, n_grid=7)
            if len(active) == 2 else pd.DataFrame()
        )

        # 4) UQ Monte-Carlo
        print("  UQ Monte-Carlo (30 samples)...")
        mc = monte_carlo(manifest, runner, met, support,
                         config=UQConfig(n_samples=30, sigma_frac=0.10, seed=7))
        s_stats = summarize(mc)
        print(f"    H mean={s_stats['H_mean']:.3f} std={s_stats['H_std']:.4f} "
              f"p05={s_stats['H_p05']:.3f} p95={s_stats['H_p95']:.3f}")
        shares = variance_shares(mc, manifest)

        # 5) Render page
        render_hazard_page(spec, sens, H0, curves, surface, mc, shares,
                           OUT / f"{spec.key}.html")

    print("\nRendering dashboard index...")
    index = render_dashboard_index(OUT, per_hazard_sens, peaks)
    print(f"  {len(per_hazard_sens)} hazards covered")
    print(f"Open: file://{index.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
