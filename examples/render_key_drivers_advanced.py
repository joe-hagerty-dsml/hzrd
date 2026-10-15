"""Advanced Key Drivers + Sobol + Structural-Uncertainty dashboard.

Builds on ``render_key_drivers_dashboard.py`` with three new pillars:

  • **Analytical formulas & symbolic derivatives** — every hazard now ships
    with a canonical sympy formulation whose partial derivatives are derived
    symbolically and rendered inline as **MathML** equations (natively drawn
    in the dashboard) alongside the numerical finite-difference value, so
    the user sees the actual math driving the sensitivity, not just a number.

  • **Sobol indices** — proper variance decomposition with **first-order**
    (S₁) and **total-order** (Sₜ) indices via Saltelli sampling. The gap
    Sₜ − S₁ is plotted as a stacked "interaction" segment so the user can
    see at a glance which parameters dominate alone vs through interaction.

  • **Structural uncertainty** — runs each hazard under multiple alternative
    foundation-kernel formulations (Hargreaves vs Priestley-Taylor vs VPD-
    only PET; logistic vs Gaussian vs hard-threshold phase partition;
    kinetic-energy vs cubic-loading wind drag; ISO 9223 vs linear-TOW vs
    log-RH corrosion). Each variant is sampled across the parameter ranges
    and the resulting distributions are overlaid so the user sees how much
    the choice of model formulation alone changes the answer.

The dashboard renders every equation as presentation MathML, generated from
the sympy expressions and drawn natively by the browser, so no typesetter is
loaded. It uses Carto Positron for the basemap, the convention everywhere
choropleths live elsewhere in the suite.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from hazard_platform.sensitivity import (
    ALL_MANIFESTS,
    ANALYTICAL_MODELS,
    KeyDriverAnalysis,
    KeyDriverConfig,
    SobolConfig,
    StructuralConfig,
    UQConfig,
    analytical_table,
    build_cross_hazard_matrix,
    exact_models_for,
    monte_carlo,
    response_curves_for_top_drivers,
    response_surface,
    run_structural_ensemble,
    sobol_indices,
    summarize_ensemble,
    variance_shares,
    variants_for,
    viz,
)

sys.path.insert(0, str(Path(__file__).parent))
from generate_all_hazards import (
    HAZARDS,
    build_h3_grid,
    synthesize_met,
    validation_banner,
)
from render_key_drivers_dashboard import (
    RUNNERS,
    _resolve_manifest_aliases,
)

OUT = Path(__file__).parent / "demo_outputs" / "key_drivers_advanced"


#: The equations are presentation MathML now, emitted by
#: ``sensitivity.viz.analytical_formula_card_html`` straight from the sympy
#: expressions, so there is nothing to typeset and the MathJax CDN tag that
#: used to live here is gone. It had become worse than redundant: it would
#: have loaded a megabyte over the network to look for ``$$`` blocks the
#: cards no longer emit.
#:
#: NOTE this page is otherwise still CDN-dependent - plotly and its basemap
#: tiles - unlike the unified dashboard. Only the mathematics is fixed here.
MATHJAX = ""


def _baseline_dict(manifest) -> dict[str, float]:
    return {p.name: float(p.baseline) for p in manifest.parameters}


def _row(*figs) -> str:
    cells = "".join(
        f'<div class="cell">{f.to_html(full_html=False, include_plotlyjs=False)}</div>'
        for f in figs
    )
    return f'<div class="row">{cells}</div>'


def _common_styles() -> str:
    return """<style>
body { font-family: -apple-system, system-ui, sans-serif; max-width: 1320px;
       margin: 1em auto; padding: 0 1em; color: #1a1a1a; }
h1 { border-bottom: 2px solid #444; padding-bottom: .25em; }
h2 { color: #2b5797; margin-top: 1.8em; }
h3 { color: #444; margin-top: 1em; }
section { margin-bottom: 2em; padding-bottom: 1em; border-bottom: 1px solid #eee; }
.row { display: flex; flex-wrap: wrap; gap: 1em; }
.cell { flex: 1 1 480px; }
nav { background: #f5f7fa; padding: .8em 1em; border-radius: 6px;
      margin-bottom: 1em; }
nav a { color: #2b5797; margin-right: 1em; text-decoration: none; }
nav a:hover { text-decoration: underline; }
table.dt { border-collapse: collapse; font-family: ui-monospace, monospace;
           font-size: .92em; margin-top: .5em; max-width: 100%; }
table.dt th, table.dt td { padding: .25em .8em; border-bottom: 1px solid #eee; }
table.dt th { background: #f5f7fa; text-align: left; }
table.dt td.num { text-align: right; font-family: ui-monospace, monospace; }
.formula-card { background: #fbfbfd; border-left: 4px solid #2b5797;
                padding: 1em 1.4em; border-radius: 4px; margin: 1em 0; }
.formula-card .formula { font-size: 1.05em; }
.formula-card .muted { color: #666; font-size: .92em; }
.lead { background: #f5f7fa; padding: 1em 1.25em; border-left: 4px solid #2b5797;
        margin: 1em 0 2em; }
.note { color: #666; font-size: .9em; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
        gap: 1em; margin: 1em 0; }
.card { display: block; padding: 1em; border-radius: 8px;
        background: #fff; border: 1px solid #ddd; text-decoration: none;
        color: inherit; }
.card:hover { box-shadow: 0 2px 12px rgba(0,0,0,.08); border-color: #2b5797; }
.ck { font-size: 1.1em; font-weight: 600; color: #2b5797; }
.cv { font-family: ui-monospace, monospace; color: #555; margin: .35em 0; }
.cm { font-size: .9em; color: #444; }
</style>"""


def render_hazard_page(spec, ctx: dict, out_path: Path) -> None:
    sens = ctx["sens"]; H0 = ctx["baseline_H"]
    curves = ctx["curves"]; surface = ctx["surface"]
    mc = ctx["mc"]; shares = ctx["shares"]
    sobol = ctx["sobol"]; structural = ctx["structural"]
    analytical_rows = ctx["analytical_rows"]
    model = ctx["analytical_model"]
    baseline = ctx["baseline"]

    # Build the figures
    tornado_overlay = viz.tornado_with_analytical_overlay(
        sens, analytical_rows,
        title=f"{spec.label} — numerical vs analytical elasticities",
    )
    sobol_fig = viz.sobol_bar_plot(
        sobol, title=f"{spec.label} — Sobol indices (first-order vs total)",
    )
    structural_fig = viz.structural_ensemble_plot(
        structural["samples"],
        title=f"{spec.label} — structural-uncertainty ensemble",
    ) if structural else None
    curve_fig = viz.response_curve_plot(
        curves, baseline_H=H0,
        title=f"{spec.label} — response curves (top 3 drivers)",
    )
    surface_fig = viz.response_surface_plot(
        surface, color_scale=spec.color_scale,
        title=f"{spec.label} — H over top-2 drivers (2D surface)",
    )
    violin = viz.uq_violin(
        mc, baseline_H=H0, title=f"{spec.label} — Monte-Carlo H distribution",
    )
    donut = viz.variance_share_donut(
        shares, title=f"{spec.label} — Pearson r² variance share",
    )

    formula_card = (
        viz.analytical_formula_card_html(model, baseline, sens)
        if model is not None else "<p class='muted'>no analytical model.</p>"
    )
    # The model above is a SURROGATE for every hazard: the composite indices
    # normalize against the whole panel, which has no closed form, which is why
    # it is compared against a finite-difference derivative of the real kernel
    # rather than trusted. Where a standards-based closed form exists, render it
    # too and say plainly that this one IS the production mathematics.
    for exact_model, exact_baseline in exact_models_for(spec.key):
        formula_card += (
            '<p class="note"><b>EXACT formula</b> — unlike the canonical form '
            'above, this is the production mathematics itself, verified against '
            'the kernel to 1e-9 by tests.</p>'
            + viz.analytical_formula_card_html(exact_model, exact_baseline)
        )

    structural_html = ""
    if structural:
        summary_html = viz.structural_summary_table_html(structural["summary"])
        structural_html = (
            f"<section><h2>Structural uncertainty — alternative kernel formulations</h2>"
            f"{_row(structural_fig)}<h3>Per-variant summary</h3>{summary_html}</section>"
        )

    body = f"""
<section><h2>Canonical formulation + symbolic derivatives</h2>
{formula_card}</section>

<section><h2>Numerical vs analytical sensitivities</h2>
{_row(tornado_overlay)}
<p class="note">Bars: finite-difference elasticities through the live hazard
pipeline (the full input → foundation → hazard chain). Diamond markers:
elasticities from the symbolic ∂H/∂x of the canonical formula. Agreement
means the canonical form captures the dominant physics; disagreement points
at a place the production kernel adds something the symbolic form omits
(threshold effects, lookup tables, rolling-window memory, …).</p></section>

<section><h2>Sobol indices — variance decomposition with interactions</h2>
{_row(sobol_fig)}
<p class="note">S₁ (blue): the share of output variance the parameter
explains <i>alone</i> when every other parameter is varied. Sₜ − S₁ (orange):
the variance share the parameter explains through interactions with the rest.
Tall orange segment = strong coupling with other drivers.</p></section>

<section><h2>Response curves — H vs each top driver</h2>{_row(curve_fig)}</section>
<section><h2>Response surface — H vs top-2 drivers</h2>{_row(surface_fig)}</section>
<section><h2>Parametric UQ</h2>{_row(violin, donut)}</section>

{structural_html}
"""

    out_path.write_text(f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>Key Drivers · {spec.label} (advanced)</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
{MATHJAX}
{_common_styles()}
</head><body>
<nav><a href="index.html">← Advanced dashboard</a></nav>
<h1>{spec.label} · Key Drivers + UQ (advanced)</h1>
{validation_banner()}
<p class="note">Baseline aggregated H = <b>{H0:.4f}</b>.
Elasticity = (x/H)·∂H/∂x. The canonical formula at the top is the symbolic
model; the bars below compare its symbolic derivatives with the numerical
end-to-end derivatives from the live hazard pipeline.</p>
<p class="note"><b>Reading a zero elasticity.</b> A parameter can reach the
index only through a <i>domain-wide min-max normalization</i>, and min-max is
invariant to an additive shift &mdash; so perturbing that whole column leaves
every normalized value unchanged and the numerical elasticity is exactly 0.
Corrosion&rsquo;s chloride and sulfur loadings are the clearest case. It does not
mean the parameter is irrelevant: it moves the <i>relative ranking</i> between
cells rather than the domain-mean H measured here, and its analytical
derivative is still non-zero.</p>
{body}
</body></html>
""")


def render_dashboard_index(out_dir: Path, per_hazard) -> Path:
    sens_map = {h: ctx["sens"] for h, ctx in per_hazard.items()}
    long_df = build_cross_hazard_matrix(sens_map)
    heatmap = viz.cross_hazard_heatmap(
        long_df, value="elasticity",
        title="Cross-hazard elasticity heatmap (numerical, RdBu)",
    )
    # Cross-hazard Sobol total-index heatmap
    sobol_rows = []
    for hk, ctx in per_hazard.items():
        for _, r in ctx["sobol"].iterrows():
            sobol_rows.append({"hazard": hk, "parameter": r["parameter"],
                               "source": r["source"], "ST": float(r["ST"])})
    sobol_long = pd.DataFrame(sobol_rows)
    sobol_heat = viz.cross_hazard_heatmap(
        sobol_long.rename(columns={"ST": "elasticity"}),
        value="elasticity",
        title="Cross-hazard total-order Sobol index Sₜ",
    ) if not sobol_long.empty else None

    cards = []
    for spec in HAZARDS:
        if spec.key not in per_hazard:
            continue
        ctx = per_hazard[spec.key]
        top = ctx["sens"].iloc[0] if not ctx["sens"].empty else None
        sobol_top = ctx["sobol"].iloc[0] if not ctx["sobol"].empty else None
        line = (
            f"top numerical: {top['parameter']} · elasticity {top['elasticity']:.2f}"
            if top is not None else "—"
        )
        sobol_line = (
            f"top Sₜ: {sobol_top['parameter']} = {sobol_top['ST']:.2f}"
            if sobol_top is not None else "—"
        )
        cards.append(
            f'<a class="card" href="{spec.key}.html">'
            f'<div class="ck">{spec.label}</div>'
            f'<div class="cv">baseline H = {ctx["baseline_H"]:.3f}</div>'
            f'<div class="cm">{line}<br/>{sobol_line}</div>'
            f'</a>'
        )

    sobol_section = (
        f"<section><h2>Cross-hazard Sobol Sₜ heatmap</h2>"
        f"{sobol_heat.to_html(full_html=False, include_plotlyjs=False)}</section>"
        if sobol_heat is not None else ""
    )

    p = out_dir / "index.html"
    p.write_text(f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>hzrd · Key Drivers (advanced)</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
{MATHJAX}
{_common_styles()}
</head><body>
<h1>Key Drivers · Sobol · Structural UQ · Foundation interplay</h1>
<div class="lead">
  <p>Per-hazard analytical $\\partial H/\\partial x$ derived symbolically from
  the canonical foundation-engine formulas, side-by-side with the numerical
  finite-difference elasticities through the live hazard pipeline; Sobol
  variance decomposition (first-order + total-order indices via Saltelli
  sampling); and a structural-uncertainty ensemble showing how H changes
  under alternative foundation-kernel formulations (e.g. Hargreaves PET vs
  Priestley-Taylor vs VPD-only).</p>
</div>
<section>
  <h2>Cross-hazard elasticity heatmap (numerical)</h2>
  {heatmap.to_html(full_html=False, include_plotlyjs=False)}
</section>
{sobol_section}
<section>
  <h2>Per-hazard pages</h2>
  <div class="grid">{"".join(cards)}</div>
</section>
<p class="note">Each per-hazard page contains: canonical sympy formula with
LaTeX-typeset partial derivatives, numerical-vs-analytical tornado, Sobol
S₁/Sₜ bars, response curves + 2D surface, parametric UQ violin + variance
donut, and the structural-uncertainty ensemble (for the eleven hazards with a
catalogued variant set: wind, drought, ice, corrosion, flood, frost_heave,
wet_dry, salt_spray, wind_fatigue, thermal_sag, galloping).</p>
<p class="note"><b>Coverage: 14 of the 16 hazard models.</b> Snow Shedding and
Line Slap are absent because their precursor builders synthesize their own
forcing instead of consuming a met frame &mdash; a met perturbation cannot reach
them &mdash; and one pipeline run takes minutes against the hundreds a sweep
needs. They are also the only two hazards without an analytical model.</p>
</body></html>
""")
    return p


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    print("Building tiny grid + 14-day winter met...")
    grid = build_h3_grid(25)
    met = _resolve_manifest_aliases(synthesize_met(grid, n_days=14))
    print(f"  -> {len(grid)} cells × 14 days = {len(met):,} met rows")

    per_hazard = {}

    for spec in HAZARDS:
        if spec.key not in RUNNERS:
            continue
        runner, sup_builder = RUNNERS[spec.key]
        support = sup_builder(grid)
        manifest = ALL_MANIFESTS[spec.key]
        baseline = _baseline_dict(manifest)

        print(f"\n=== {spec.label} ===")
        # Sensitivities + response analysis
        sens, H0 = KeyDriverAnalysis(
            manifest, runner, KeyDriverConfig(perturbation_frac=0.05),
        ).run(met, support)
        if sens.empty:
            print(f"  no drivers active for {spec.label}; skipping")
            continue
        print(f"  baseline H = {H0:.4f}; top: {sens.iloc[0]['parameter']} "
              f"(elasticity {sens.iloc[0]['elasticity']:.3f})")
        curves = response_curves_for_top_drivers(
            manifest, sens, runner, met, support, top_k=3, n_points=9,
        )
        by_name = {p.name: p for p in manifest.parameters}
        active = [by_name[r["parameter"]] for _, r in sens.head(2).iterrows()
                  if r["parameter"] in by_name]
        surface = (
            response_surface(active[0], active[1], runner, manifest.output_col,
                             met, support, n_grid=7)
            if len(active) == 2 else pd.DataFrame()
        )

        # Parametric UQ
        print("  Monte-Carlo UQ (30 samples)...")
        mc = monte_carlo(manifest, runner, met, support,
                         config=UQConfig(n_samples=30, sigma_frac=0.10, seed=7))
        shares = variance_shares(mc, manifest)

        # Sobol indices
        print("  Sobol indices (n_base=15)...")
        sobol = sobol_indices(manifest, runner, met, support,
                              config=SobolConfig(n_base=15, seed=11))

        # Analytical formula + symbolic derivatives
        model = ANALYTICAL_MODELS.get(spec.key)
        analytical_rows = analytical_table(spec.key, baseline) if model else []

        # Structural ensemble (for hazards with catalogued variants)
        variants = variants_for(spec.key)
        structural = None
        if variants:
            print(f"  Structural ensemble ({len(variants)} variants, 80 samples)...")
            ens = run_structural_ensemble(
                manifest, variants,
                config=StructuralConfig(n_samples=80, seed=23),
            )
            structural = {"samples": ens, "summary": summarize_ensemble(ens)}

        ctx = dict(
            sens=sens, baseline_H=H0, curves=curves, surface=surface,
            mc=mc, shares=shares, sobol=sobol,
            analytical_rows=analytical_rows, analytical_model=model,
            baseline=baseline, structural=structural,
        )
        per_hazard[spec.key] = ctx
        render_hazard_page(spec, ctx, OUT / f"{spec.key}.html")

    print("\nRendering dashboard index...")
    index = render_dashboard_index(OUT, per_hazard)
    print(f"  {len(per_hazard)} hazards covered")
    print(f"Open: file://{index.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
