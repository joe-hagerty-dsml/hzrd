"""Full-RI visual demo at 70 m hex granularity across all 16 hazards.

Builds the canonical Rhode Island hex grid at H3 res-10 (~70 m hex bin),
samples it down to a viz-tractable count, synthesizes 30 days of
gridMET-style winter met (deterministic by design; ``GridMETReader`` reaches the
live THREDDS server for real met), runs every hazard model on that real-shaped
grid, and writes a self-contained Plotly HTML dashboard.

Terrain, soils, land cover and conductor come from the real readers wherever they
reach a cell - see ``examples/real_support.py``.

Output: examples/demo_outputs/ri_state_demo/{*.html, index.html}
"""

from __future__ import annotations

import datetime as _dt
import sys
from pathlib import Path

import h3
import numpy as np
import pandas as pd

from hazard_platform.config.loader import load_domain_config
from hazard_platform.spatial.domain import build_fine_grid
from hazard_platform.viz import interactive as viz

# Reuse the proven generate_all_hazards.py runner registry — it already
# covers all 16 hazards including the precursor-builder support pipelines
# (snow shedding, line slap). examples/ isn't a package, so add it to path.
sys.path.insert(0, str(Path(__file__).parent))
from generate_all_hazards import (
    validation_banner,  # noqa: E402
    HAZARDS, RunContext, _ensure_centroids, synthesize_met,
)

OUT = Path(__file__).parent / "demo_outputs" / "ri_state_demo"


def _sample_hexes_uniformly(grid: pd.DataFrame, n: int, seed: int = 7) -> pd.DataFrame:
    """Spread an ``n``-cell sample evenly across the RI bbox.

    Plotly choropleth gets heavy past ~10 k cells; uniformly sampling keeps
    full-state spatial coverage at a viz-tractable size.
    """
    if len(grid) <= n:
        return grid.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    bins_per_axis = int(np.ceil(np.sqrt(n)))
    lat_bins = pd.cut(grid["centroid_lat"], bins=bins_per_axis, labels=False)
    lon_bins = pd.cut(grid["centroid_lon"], bins=bins_per_axis, labels=False)
    bin_ids = lat_bins.astype(int) * bins_per_axis + lon_bins.astype(int)
    take = max(1, n // (bins_per_axis * bins_per_axis))
    selected_idx: list[int] = []
    for _, group_idx in grid.groupby(bin_ids).groups.items():
        sample_n = min(len(group_idx), take)
        chosen = rng.choice(np.asarray(group_idx), size=sample_n, replace=False)
        selected_idx.extend(chosen.tolist())
    return grid.loc[selected_idx].reset_index(drop=True)


def _build_ri_70m_sample(n_cells: int = 6000) -> tuple[pd.DataFrame, object]:
    """Build the full RI canonical grid then sample to ``n_cells`` for viz."""
    domain = load_domain_config(Path("configs/domain/rhode_island.yaml"))
    # Use the fine grid (res-10 ~ 70 m hex) so the viz reflects the real
    # output scale the docker container will produce.
    fine = build_fine_grid(domain, fine_resolution=10)
    fine = fine.drop(columns=[c for c in ("h3_index_res9",) if c in fine.columns])
    fine = fine.rename(columns={"h3_index_res10": "h3_index_res9"})
    # Attach the gridMET grid_cell_id and parent res-7/8 so the existing
    # hazard pipelines and viz are happy.
    if "grid_cell_id" not in fine.columns:
        fine["grid_cell_id"] = [f"g_{i}" for i in range(len(fine))]
    fine["h3_res7"] = fine["h3_index_res9"].map(lambda c: h3.cell_to_parent(c, 7))
    fine["h3_res8"] = fine["h3_index_res9"].map(lambda c: h3.cell_to_parent(c, 8))

    sampled = _sample_hexes_uniformly(fine, n_cells)
    return sampled, domain


def _render_full_dashboard(
    golds: dict[str, pd.DataFrame], out_dir: Path,
) -> dict[str, list[Path]]:
    """Per-hazard 4-figure suite + multi-hazard compare + index."""
    out_dir.mkdir(parents=True, exist_ok=True)
    by_hazard: dict[str, list[Path]] = {}
    for spec in HAZARDS:
        if spec.key not in golds:
            continue
        gold = golds[spec.key]
        col = spec.index_col
        conf = "confidence_score" if "confidence_score" in gold.columns else None
        paths: list[Path] = []

        for suffix, fig in [
            ("choropleth_mean",
             viz.choropleth(gold, value_col=col, aggregate="mean",
                            color_scale=spec.color_scale,
                            title=f"{spec.label} hazard — mean across 30 winter days "
                                  f"(70 m hex, full RI coverage)")),
            ("time_series",
             viz.time_series(gold, value_cols=[col], confidence_col=conf,
                             title=f"{spec.label} hazard — daily mean ± uncertainty")),
            ("distribution",
             viz.distribution(gold, value_col=col, kind="hist",
                              title=f"{spec.label} hazard distribution (all hexes × days)")),
            ("dashboard",
             viz.hazard_dashboard(
                 gold, value_col=col,
                 cell=gold.groupby("h3_index_res9")[col].mean().idxmax(),
                 color_scale=spec.color_scale,
                 title=f"{spec.label} dashboard — focus on worst-affected hex")),
        ]:
            p = out_dir / f"{spec.key}_{suffix}.html"
            fig.write_html(p, include_plotlyjs="cdn")
            paths.append(p)
        by_hazard[spec.key] = paths

    # Cross-hazard compare
    compare = viz.multi_hazard_compare(
        {spec.label: golds[spec.key] for spec in HAZARDS if spec.key in golds},
        value_col_by_hazard={spec.label: spec.index_col for spec in HAZARDS if spec.key in golds},
        title="Rhode Island — all 16 hazards over 30 winter days",
    )
    (out_dir / "multi_hazard_compare.html").write_text("")  # placeholder
    compare.write_html(out_dir / "multi_hazard_compare.html", include_plotlyjs="cdn")
    return by_hazard


def _build_index(out_dir: Path, by_hazard: dict[str, list[Path]]) -> Path:
    sections = []
    for spec in HAZARDS:
        items = "\n".join(
            f'<li><a href="{p.name}">'
            f'{p.stem.replace(spec.key + "_", "").replace("_", " ").title()}'
            f'</a></li>'
            for p in by_hazard.get(spec.key, [])
        )
        if items:
            sections.append(f"<h2>{spec.label}</h2>\n<ul>{items}</ul>")
    body = "\n".join(sections)
    p = out_dir / "index.html"
    p.write_text(f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>hzrd · RI state demo</title>
<style>
body {{ font-family: -apple-system, system-ui, sans-serif; max-width: 860px;
       margin: 3em auto; padding: 0 1em; color: #1a1a1a; }}
h1 {{ border-bottom: 2px solid #444; padding-bottom: .25em; }}
h2 {{ margin-top: 1.6em; color: #2b5797; }}
li {{ margin: .25em 0; }}
a {{ color: #2b5797; text-decoration: none; }}
a:hover {{ text-decoration: underline; }}
.lead {{ background: #f5f7fa; padding: 1em 1.25em; border-left: 4px solid #2b5797; }}
.note {{ color: #666; font-size: .9em; }}
</style></head><body>
<h1>Rhode Island — full-state hazard demo · 70 m hex</h1>
{validation_banner()}
<div class="lead">
<p><strong>16 hazard models</strong> running over the canonical RI domain at
<strong>H3 res-10 (~70 m hex bin)</strong>, 30 days of winter forcing,
all on the production foundation engines (terrain, climatology, hydrology,
phase, energy balance, moisture, soil state, spatial topology, resolution
crosswalk, uncertainty).</p>
<p><strong><a href="multi_hazard_compare.html">▶ Multi-hazard comparison
(all 9 indices, daily mean across the state)</a></strong></p>
</div>
{body}
<p class="note">Generated by <code>examples/render_ri_state_demo.py</code>.
Met forcing here is synthesized to match gridMET's daily distribution while
this runs outside the docker container; inside the container, real gridMET
4 km daily met is downloaded from the climatologylab THREDDS endpoint and
apportioned to 70 m hex via <code>foundation.resolution</code>. Per-hazard
support frames (terrain, soils, land cover) currently come from the
existing mock generators; the DEM, NLCD, and SSURGO real readers are the
next phase. Confidence bands come from <code>foundation.uncertainty</code>.</p>
</body></html>
""")
    return p


def main() -> int:
    print("Building RI canonical grid at H3 res-10 (~70 m hex)...")
    grid, domain = _build_ri_70m_sample(n_cells=6000)
    print(f"  -> {len(grid)} hexes spanning lat "
          f"{grid['centroid_lat'].min():.3f}..{grid['centroid_lat'].max():.3f}, "
          f"lon {grid['centroid_lon'].min():.3f}..{grid['centroid_lon'].max():.3f}")

    print("Synthesizing 30 days of winter met (gridMET-shaped)...")
    met = synthesize_met(grid, n_days=30)
    print(f"  -> {len(met):,} met rows")

    end = _dt.date(2020, 1, 30)
    ctx = RunContext(grid=grid, met=met, domain=domain,
                     start=_dt.date(2020, 1, 1), end=end)

    golds: dict[str, pd.DataFrame] = {}
    for spec in HAZARDS:
        print(f"Running {spec.label}...")
        try:
            gold = _ensure_centroids(spec.runner(ctx), grid)
        except Exception as exc:
            print(f"  !! {spec.label} FAILED: {type(exc).__name__}: {exc}")
            continue
        print(f"  -> {len(gold):,} rows")
        golds[spec.key] = gold

    print(f"Rendering viz suite to {OUT}...")
    OUT.mkdir(parents=True, exist_ok=True)
    by_hazard = _render_full_dashboard(golds, OUT)
    index = _build_index(OUT, by_hazard)
    n = sum(len(v) for v in by_hazard.values()) + 2  # compare + index
    print(f"  -> wrote {n} HTML files")
    print()
    print(f"Open: file://{index.resolve()}")
    return 0 if len(golds) == len(HAZARDS) else 1


if __name__ == "__main__":
    sys.exit(main())
