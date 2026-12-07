"""Visualize the trailing-window spin-up fix, hazard by hazard.

Every composite hazard index is a weighted blend of min-max-normalized
terms. A plain trailing-window kernel is NaN for its first ``window - 1``
samples, the composite reads an undefined term as "none", and the index
therefore JUMPS on the day the window first fills. That jump is an artifact
of how much record precedes a day, not of that day's weather.

This script renders the before/after for every converted hazard:

* ``<hazard>_index.html``   - the index itself, with the window-fill days
  marked. Before: flat, then a cliff. After: a smooth ramp into a plateau.
* ``<hazard>_deltas.html``  - ``|index(t) - index(t-1)|`` on a log axis,
  where the artifact is unmistakable: a single spike two orders of
  magnitude above every other day.
* ``<hazard>_drivers.html`` - the windowed columns themselves, NaN gap
  versus partial accumulation.
* ``summary.html``          - boundary jump before vs after, all hazards.

**The forcing is held CONSTANT** - every met variable, and the chemistry and
ice-gold frames too - so any movement in the index is structural by
construction. That matters: under real weather a 0.27 step hides inside
ordinary day-to-day variation. It also bites in the other direction - the
shared test fixtures are periodic (chemistry by day of year, ice load modulo
89 days), and that periodicity lands a sawtooth on exactly the 90-day
boundary under inspection, which reads as a model defect that is not there.

The "before" curves are produced in-process by swapping the ``*_partial``
kernels back for their plain counterparts, so this stays reproducible
without reference to a git revision.

Usage::

    .venv/bin/python examples/render_spinup_windows.py [--n-days 240]
"""

from __future__ import annotations

import argparse
import contextlib
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

sys.path.insert(0, str(Path(__file__).parent))

from generate_all_hazards import (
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

from hazard_platform.foundation.moisture import kernels as moisture_kernels
from hazard_platform.foundation.soil_state import (
    kernels as soil_state_kernels,
)
from hazard_platform.foundation.temporal import rolling
from hazard_platform.hazards.corrosion.pipeline import (
    CorrosionHazardPipeline,
)
from hazard_platform.hazards.drought.pipeline import DroughtHazardPipeline
from hazard_platform.hazards.flood.pipeline import FloodHazardPipeline
from hazard_platform.hazards.frost_heave.pipeline import (
    FrostHeaveHazardPipeline,
)
from hazard_platform.hazards.galloping.pipeline import (
    GallopingHazardPipeline,
)
from hazard_platform.hazards.ice.pipeline import IceHazardPipeline
from hazard_platform.hazards.salt_spray.pipeline import (
    SaltSprayHazardPipeline,
)
from hazard_platform.hazards.snow.pipeline import SnowHazardPipeline
from hazard_platform.hazards.soil.pipeline import SoilHazardPipeline
from hazard_platform.hazards.thermal.pipeline import ThermalHazardPipeline
from hazard_platform.hazards.thermal_sag.pipeline import (
    ThermalSagHazardPipeline,
)
from hazard_platform.hazards.wet_dry.pipeline import WetDryHazardPipeline
from hazard_platform.hazards.wind.pipeline import WindHazardPipeline
from hazard_platform.hazards.wind_fatigue.pipeline import (
    WindFatigueHazardPipeline,
)

# Days on which a trailing window first fills (0-indexed): the 3- and 7-day
# short windows ice, snow, soil and wind use, then 30, 90 and 180.
BOUNDARIES = (2, 6, 29, 89, 179)

BEFORE_COLOR = "#c0392b"
AFTER_COLOR = "#1a7f5a"


# ---------------------------------------------------------------------------
# The "before" state: partial kernels swapped back for the plain ones
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def plain_windows() -> object:
    """Temporarily restore the pre-fix (NaN spin-up) kernel behaviour.

    The hazard kernels resolve these by attribute lookup at call time, so
    rebinding the module attributes is enough - the same technique the
    mutation tests use to prove the fix has teeth.
    """
    patches = [
        (rolling, "rolling_sum_partial", rolling.rolling_sum),
        (rolling, "rolling_sum_partial_scaled", rolling.rolling_sum),
        (rolling, "rolling_mean_partial", rolling.rolling_mean),
        (rolling, "rolling_max_partial", rolling.rolling_max),
        (rolling, "rolling_std_partial", rolling.rolling_std),
        (
            rolling, "rolling_exceedance_count_partial",
            rolling.rolling_exceedance_count,
        ),
        (
            rolling, "rolling_range_partial",
            lambda x, window: soil_state_kernels.moisture_cycle_amplitude(
                x, window=window,
            ),
        ),
        (
            moisture_kernels, "time_of_wetness_partial",
            moisture_kernels.time_of_wetness,
        ),
        (
            moisture_kernels, "wet_dry_cycle_count_partial",
            moisture_kernels.wet_dry_cycle_count,
        ),
        (
            soil_state_kernels, "moisture_cycle_amplitude_partial",
            soil_state_kernels.moisture_cycle_amplitude,
        ),
    ]
    saved = [(mod, name, getattr(mod, name)) for mod, name, _ in patches]
    try:
        for mod, name, replacement in patches:
            setattr(mod, name, replacement)
        yield
    finally:
        for mod, name, original in saved:
            setattr(mod, name, original)


# ---------------------------------------------------------------------------
# Constant forcing
# ---------------------------------------------------------------------------
def constant_met(grid: pd.DataFrame, n_days: int) -> pd.DataFrame:
    """``synthesize_met`` with every variable held flat in time."""
    met = synthesize_met(grid, n_days)
    cells = grid["h3_index_res9"].tolist()
    first = met[met["h3_index_res9"] == cells[0]].sort_values("date")
    varying = [
        c for c in met.columns
        if c not in ("h3_index_res9", "date", "timestamp")
    ]
    flat = first.copy()
    for col in varying:
        if flat[col].dtype.kind in "fi":
            # The MEAN, not the median. Precipitation is intermittent - 60%
            # of days are dry in this fixture - so its median is exactly
            # zero, which silences every precipitation-driven window and
            # makes a rain-fed hazard untestable. Flood in particular reads
            # as perfectly flat under a zero-rain fixture.
            flat[col] = float(np.nanmean(first[col].to_numpy()))
    return pd.concat(
        [flat.assign(h3_index_res9=c) for c in cells], ignore_index=True,
    )[met.columns.tolist()]


def constant_chem(met: pd.DataFrame) -> pd.DataFrame:
    """Flat chemistry deposition (the shared fixture varies by day of year)."""
    chem = met[["h3_index_res9", "date"]].copy()
    for col, value in (
        ("chloride_dry_mg_m2_day", 1.0),
        ("chloride_wet_mg_m2_day", 0.5),
        ("chloride_total_mg_m2_day", 1.5),
        ("chloride_concentration_mg_l", 3.0),
        ("sulfur_dry_mg_m2_day", 0.4),
        ("sulfur_nitrogen_wet_mg_m2_day", 0.2),
    ):
        chem[col] = value
    return chem


def constant_ice(met: pd.DataFrame) -> pd.DataFrame:
    """Flat ice load near the peak of the Den Hartog response."""
    ice = met[["h3_index_res9", "date"]].copy()
    ice["cumulative_icing_exposure_3d"] = 2.0
    return ice


# ---------------------------------------------------------------------------
# What to render
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Case:
    """One converted hazard, and what to plot for it."""

    key: str
    label: str
    index_col: str
    runner: Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame]
    # Windowed columns to show, and the pre-fix NaN run length of each.
    drivers: tuple[str, ...]
    note: str


CASES: list[Case] = [
    Case(
        "flood", "Flood Support", "flood_hazard_index",
        lambda met, grid: FloodHazardPipeline().run(met, _flood_support(grid)),
        ("antecedent_precipitation_3d", "antecedent_precipitation_7d",
         "antecedent_precipitation_30d", "saturation_persistence",
         "water_input_7d", "peak_water_input_7d"),
        "Seven NaN columns, the most of any hazard, yet its index barely "
        "stepped - so it was never on the list until the columns themselves "
        "were audited. It is also the hazard that exposed the fixture bug "
        "below: with precipitation held at its MEDIAN of zero, a rain-fed "
        "model has nothing to accumulate and reads as perfectly flat.",
    ),
    Case(
        "ice", "Ice Accretion", "ice_hazard_index",
        lambda met, grid: IceHazardPipeline().run(met, grid),
        ("cumulative_icing_exposure_3d", "cumulative_icing_exposure_7d",
         "cumulative_icing_exposure_30d", "icing_exceedance_count_7d"),
        "Short windows, so the blind spot was days rather than months - but "
        "the 7-day exposure feeds the index and the jump was 0.11. Its ramp "
        "is the steepest of any hazard: a 7-day window fills a seventh of "
        "its range per day.",
    ),
    Case(
        "snow", "Wet Snow Accretion", "snow_hazard_index",
        lambda met, grid: SnowHazardPipeline().run(met, grid),
        ("cumulative_snow_exposure_3d", "cumulative_snow_exposure_7d",
         "cumulative_snow_exposure_30d", "snow_exceedance_count_7d"),
        "Same shape as ice: 3/7/30-day exposures plus a 7-day exceedance "
        "count.",
    ),
    Case(
        "drought", "Dryness & Drought", "drought_hazard_index",
        lambda met, grid: DroughtHazardPipeline().run(met, _drought_support(grid)),
        ("cwd_30d", "cwd_90d", "cwd_180d", "spei_90d",
         "soil_dryness_persistence_30d"),
        "The worst blind spot in the platform: 30/90/180-day deficits, so "
        "the long drought signals were undefined for SIX MONTHS. It also "
        "needed the only scaled variant - SPEI z-scores the deficit, and a "
        "z-score of a ramp is a monthly sawtooth, not a bias.",
    ),
    Case(
        "soil", "Soil Saturation", "hazard_index",
        lambda met, grid: SoilHazardPipeline().run(met, _soil_support(grid)),
        ("saturation_rolling_mean_7d", "saturation_rolling_max_7d",
         "saturation_rolling_std_7d", "wet_day_count_7d",
         "exceedance_count_7d"),
        "Needed the max and std partial variants. A sample standard "
        "deviation is undefined for one observation, so its first entry is "
        "0.0 by convention - 'no spread observed yet'.",
    ),
    Case(
        "wind", "Wind Loading", "hazard_index",
        lambda met, grid: WindHazardPipeline().run(met, _wind_support(grid)),
        ("pressure_rolling_mean_7d", "pressure_rolling_max_7d",
         "windowed_cumulative_7d", "directional_persistence_7d",
         "exceedance_count_7d"),
        "Directional persistence is a per-row Python loop kept bit-exact on "
        "purpose, so it was converted by widening its slice rather than by "
        "swapping a kernel.",
    ),
    Case(
        "frost_heave", "Frost Heave", "frost_heave_hazard_index",
        lambda met, grid: FrostHeaveHazardPipeline().run(
            met, _frost_heave_support(grid),
        ),
        ("freeze_thaw_cycles_30d", "cyclic_loosening_index",
         "moisture_cycle_amplitude"),
        "Already had a hand-rolled partial accumulator for its freezing "
        "index - the first instance of this idea in the codebase, from the "
        "build where a 60-day window blinded the model for two months. "
        "``cyclic_loosening_index`` is the gated form of the cycle count "
        "and is what the hazard index weighs, so it inherits that same "
        "30-day window and belongs on this plot beside its raw source.",
    ),
    Case(
        "salt_spray", "Salt Spray", "salt_spray_hazard_index",
        lambda met, grid: SaltSprayHazardPipeline().run(
            met, _salt_spray_support(grid),
        ),
        ("onshore_event_count_30d", "time_of_wetness"),
        "Time of wetness gates the flashover term, so the NaN blanked it "
        "for a month.",
    ),
    Case(
        "wind_fatigue", "Wind-Induced Fatigue", "wind_fatigue_hazard_index",
        lambda met, grid: WindFatigueHazardPipeline().run(
            met, _wind_fatigue_support(grid), None,
        ),
        ("wind_speed_std_3d", "endurance_exceedance_days_30d"),
        "A 3-day standard deviation and a 30-day exceedance count.",
    ),

    Case(
        "thermal", "Thermal Stress", "thermal_hazard_index",
        lambda met, grid: ThermalHazardPipeline().run(met, grid),
        ("cumulative_thermal_exposure_30d", "hot_day_count_30d",
         "freeze_day_count_30d", "rolling_mean_temp_30d"),
        "Three of eight index terms came from 30-day windows, so the whole "
        "first month read as no accumulated exposure and no hot days.",
    ),
    Case(
        "corrosion", "Atmospheric Corrosion", "corrosion_hazard_index",
        lambda met, grid: CorrosionHazardPipeline().run(
            met, constant_chem(met), _corrosion_support(grid),
        ),
        ("cumulative_corrosion_exposure_30d", "wet_dry_cycles",
         "tow_rolling_mean_30d"),
        "The wet-dry cycle count and the 30-day exposure both feed the "
        "index. This step was the hardest to see: the shared chemistry "
        "fixture varies daily and swamped it.",
    ),
    Case(
        "wet_dry", "Wet-Dry Cycling", "wet_dry_hazard_index",
        lambda met, grid: WetDryHazardPipeline().run(met, _wet_dry_support(grid)),
        ("moisture_cycle_amplitude", "surface_wet_dry_cycles",
         "time_of_wetness"),
        "The amplitude window is 90 days, so the blind spot was three "
        "months - and amplitude is the term this model exists to score.",
    ),
    Case(
        "thermal_sag", "Thermal Sag", "thermal_sag_hazard_index",
        lambda met, grid: ThermalSagHazardPipeline().run(
            met, _thermal_sag_support(grid), None,
        ),
        ("sag_exceedance_days_30d",),
        "Fixed first. Nothing had ever asserted anything about this "
        "column, which is why the step went unnoticed.",
    ),
    Case(
        "galloping", "Galloping Support", "galloping_hazard_index",
        lambda met, grid: GallopingHazardPipeline().run(
            met, _galloping_support(grid), None, constant_ice(met),
        ),
        ("galloping_episode_days_30d",),
        "Caught during the build, before the hazard was ever committed.",
    ),
]


def series_for(case: Case, met: pd.DataFrame, grid: pd.DataFrame) -> dict:
    """Run the hazard twice - plain windows, then partial - for one cell."""
    cell = grid["h3_index_res9"].iloc[0]

    def _one(gold: pd.DataFrame) -> pd.DataFrame:
        return (
            gold[gold["h3_index_res9"] == cell]
            .sort_values("date")
            .reset_index(drop=True)
        )

    with plain_windows():
        before = _one(case.runner(met, grid))
    after = _one(case.runner(met, grid))
    return {"before": before, "after": after}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _boundary_shapes(fig: go.Figure, n: int) -> None:
    """Mark each day a trailing window first fills."""
    for b in BOUNDARIES:
        if b >= n:
            continue
        fig.add_vline(
            x=b, line_dash="dot", line_color="#888", line_width=1,
            annotation_text=f"{b + 1}-day window fills",
            annotation_position="top left",
            annotation_font=dict(size=10, color="#666"),
        )


def index_figure(case: Case, data: dict) -> go.Figure:
    """The index itself: flat-then-cliff against ramp-then-plateau."""
    before = data["before"][case.index_col].to_numpy(dtype=float)
    after = data["after"][case.index_col].to_numpy(dtype=float)
    x = np.arange(len(after))
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=before, name="before — plain trailing window",
        line=dict(color=BEFORE_COLOR, width=2),
    ))
    fig.add_trace(go.Scatter(
        x=x, y=after, name="after — partial windows",
        line=dict(color=AFTER_COLOR, width=2),
    ))
    _boundary_shapes(fig, len(x))
    jumps = ", ".join(
        f"day {b + 1}: {abs(before[b] - before[b - 1]):.4f} &#8594; "
        f"{abs(after[b] - after[b - 1]):.4f}"
        for b in BOUNDARIES if b < len(x)
    )
    fig.update_layout(
        title=(
            f"{case.label} — hazard index under CONSTANT forcing<br>"
            f"<sup>Every input held flat, so all movement is structural. "
            f"Boundary jump {jumps}</sup>"
        ),
        xaxis_title="day of record", yaxis_title=case.index_col,
        template="plotly_white", hovermode="x unified", height=520,
    )
    return fig


def delta_figure(case: Case, data: dict) -> go.Figure:
    """Per-day change on a log axis, where the artifact is a lone spike."""
    fig = go.Figure()
    for label, color in (("before", BEFORE_COLOR), ("after", AFTER_COLOR)):
        y = np.abs(np.diff(data[label][case.index_col].to_numpy(dtype=float)))
        fig.add_trace(go.Scatter(
            x=np.arange(1, len(y) + 1), y=np.maximum(y, 1e-9),
            name=label, line=dict(color=color, width=1.5),
        ))
    _boundary_shapes(fig, len(data["after"]))
    fig.update_layout(
        title=(
            f"{case.label} — |change in index per day| (log scale)<br>"
            "<sup>The artifact is a single spike orders of magnitude above "
            "every other day</sup>"
        ),
        xaxis_title="day of record", yaxis_title="|&Delta; index|",
        yaxis_type="log", template="plotly_white", hovermode="x unified",
        height=520,
    )
    return fig


def driver_figure(case: Case, data: dict) -> go.Figure:
    """The windowed columns: NaN gap against partial accumulation."""
    present = [c for c in case.drivers if c in data["after"].columns]
    # A DECLARED DRIVER THAT IS NOT THERE IS A MISTAKE, NOT AN ABSENCE.
    # This list is hand-kept, so a typo or a renamed gold column used to
    # drop a curve silently and leave a plot that looked complete - the
    # same class of defect as the hand-kept column list that killed a
    # dashboard feature without failing anything.
    missing = [c for c in case.drivers if c not in data["after"].columns]
    if missing:
        raise KeyError(
            f"{case.key}: declared spin-up drivers {missing} are not in the "
            f"gold frame; it has "
            f"{sorted(c for c in data['after'].columns if '30d' in c or 'index' in c)}"
        )
    fig = go.Figure()
    for i, col in enumerate(present):
        dash = ["solid", "dash", "dot", "dashdot"][i % 4]
        for label, color in (("before", BEFORE_COLOR), ("after", AFTER_COLOR)):
            y = data[label][col].to_numpy(dtype=float)
            fig.add_trace(go.Scatter(
                x=np.arange(len(y)), y=y, name=f"{col} ({label})",
                line=dict(color=color, width=1.6, dash=dash),
                legendgroup=col, connectgaps=False,
            ))
    _boundary_shapes(fig, len(data["after"]))
    fig.update_layout(
        title=(
            f"{case.label} — the windowed columns themselves<br>"
            "<sup>Before: a gap, then a cliff (NaN is not plotted). "
            "After: accumulation from day one</sup>"
        ),
        xaxis_title="day of record", yaxis_title="value",
        template="plotly_white", hovermode="x unified", height=560,
    )
    return fig


def summary_figure(rows: list[dict]) -> go.Figure:
    """Boundary jump before vs after, every converted hazard."""
    labels = [r["label"] for r in rows]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=labels, y=[r["before"] for r in rows], name="before",
        marker_color=BEFORE_COLOR,
        text=[f"{r['before']:.3f}" for r in rows], textposition="outside",
    ))
    fig.add_trace(go.Bar(
        x=labels, y=[r["after"] for r in rows], name="after",
        marker_color=AFTER_COLOR,
        text=[f"{r['after']:.4f}" for r in rows], textposition="outside",
    ))
    fig.add_hline(
        y=0.02, line_dash="dash", line_color="#444",
        annotation_text="test threshold (0.02)", annotation_position="right",
    )
    fig.update_layout(
        title=(
            "Index jump on the day a trailing window fills<br>"
            "<sup>Constant forcing, so any jump is an artifact. Log axis: "
            "the fix is one to three orders of magnitude</sup>"
        ),
        yaxis_title="|&Delta; index| at the boundary", yaxis_type="log",
        barmode="group", template="plotly_white", height=520,
    )
    return fig


def build_index(
    out_dir: Path, written: dict[str, list[Path]], rows: list[dict],
) -> Path:
    """Write the landing page: the before/after table plus per-hazard links."""
    table = "\n".join(
        f"<tr><td>{r['label']}</td><td>day {r['day']}</td>"
        f"<td class='bad'>{r['before']:.4f}</td>"
        f"<td class='good'>{r['after']:.4f}</td>"
        f"<td>{r['before'] / max(r['after'], 1e-12):,.0f}&times;</td></tr>"
        for r in rows
    )
    sections = []
    for case in CASES:
        items = "\n".join(
            f'<li><a href="{p.name}">'
            f'{p.stem.replace(case.key + "_", "").replace("_", " ").title()}'
            f"</a></li>"
            for p in written.get(case.key, [])
        )
        sections.append(
            f"<h2>{case.label}</h2><p class='note'>{case.note}</p><ul>{items}</ul>",
        )
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>hazard-platform — trailing-window spin-up</title>
<style>
body {{ font-family: -apple-system, system-ui, sans-serif; max-width: 860px;
       margin: 3em auto; padding: 0 1em; color: #222; line-height: 1.5; }}
h1 {{ border-bottom: 2px solid #444; padding-bottom: .25em; }}
h2 {{ margin-top: 1.6em; color: #2b5797; }}
li {{ margin: .25em 0; }}
a {{ color: #2b5797; text-decoration: none; }}
a:hover {{ text-decoration: underline; }}
table {{ border-collapse: collapse; margin: 1.2em 0; width: 100%; }}
th, td {{ border-bottom: 1px solid #ddd; padding: .45em .6em; text-align: left; }}
th {{ background: #f6f7f9; }}
.bad {{ color: #c0392b; font-weight: 600; }}
.good {{ color: #1a7f5a; font-weight: 600; }}
.note {{ color: #555; font-size: .92em; margin: .3em 0 .6em; }}
.foot {{ color: #666; font-size: .88em; margin-top: 2em; }}
code {{ background: #f2f3f5; padding: .1em .35em; border-radius: 3px; }}
</style></head><body>
<h1>Trailing-window spin-up</h1>
<p>A plain trailing-window kernel is NaN for its first <code>window - 1</code>
samples. Every composite hazard index blends min-max-normalized terms, so an
undefined term reads as <em>none</em> &mdash; and the index steps up on the day
the window first fills. That step is an artifact of how much record precedes a
day, not of that day&rsquo;s weather.</p>
<p><a href="summary.html"><strong>&#9656; Summary &mdash; boundary jump, all
hazards</strong></a></p>
<table>
<tr><th>Hazard</th><th>Boundary</th><th>Before</th><th>After</th><th>Improvement</th></tr>
{table}
</table>
<p>What remains is a <strong>ramp, not a step</strong>: while a window fills, the
trailing aggregate genuinely grows, so the index climbs and then flattens. The
value is continuous; only the slope changes. A short window ramps steeply for
that reason &mdash; a 7-day window covers a seventh of its range per day, so ice
and snow legitimately move ~0.04/day early on while a 30-day window moves
~0.008/day. The test that guards this compares each boundary against the days
immediately before it rather than against an absolute bound, because only the
ratio distinguishes a ramp (~1.0&times;) from a step (unbounded).</p>
{"".join(sections)}
<p class="foot">Generated by <code>examples/render_spinup_windows.py</code>.
Forcing is held constant &mdash; met, chemistry and ice gold alike &mdash; so any
movement is structural. &ldquo;Before&rdquo; curves come from swapping the
<code>*_partial</code> kernels back for their plain counterparts in-process, so
this is reproducible without reference to a git revision. Eight hazards still
<code>snow_shedding</code> and <code>line_slap</code> are converted too but are
not shown here: their precursor builders synthesize their own forcing instead
of taking a met frame, so constant forcing cannot reach them, and their indices
move ~0.1/day on that forcing &mdash; larger than any spin-up step. Their
conversion is pinned at kernel level instead.</p>
</body></html>
"""
    p = out_dir / "index.html"
    p.write_text(html)
    return p


def main(argv: list[str] | None = None) -> int:
    """Render the suite; returns a process exit code."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-cells", type=int, default=4)
    ap.add_argument("--n-days", type=int, default=240)
    ap.add_argument(
        "--output-dir", type=Path,
        default=Path(__file__).parent / "demo_outputs" / "spinup_windows",
    )
    args = ap.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    grid = build_h3_grid(n_cells=args.n_cells)
    met = constant_met(grid, args.n_days)
    print(f"Constant forcing: {args.n_cells} cells x {args.n_days} days")

    written: dict[str, list[Path]] = {}
    rows: list[dict] = []
    for case in CASES:
        data = series_for(case, met, grid)
        before = data["before"][case.index_col].to_numpy(dtype=float)
        after = data["after"][case.index_col].to_numpy(dtype=float)
        # Report the boundary that moved most before the fix.
        worst = max(
            (b for b in BOUNDARIES if b < len(before)),
            key=lambda b: abs(before[b] - before[b - 1]),
        )
        rows.append({
            "label": case.label, "day": worst + 1,
            "before": float(abs(before[worst] - before[worst - 1])),
            "after": float(abs(after[worst] - after[worst - 1])),
        })
        paths = []
        for fig, suffix in (
            (index_figure(case, data), "index"),
            (delta_figure(case, data), "deltas"),
            (driver_figure(case, data), "drivers"),
        ):
            p = args.output_dir / f"{case.key}_{suffix}.html"
            fig.write_html(p, include_plotlyjs="cdn")
            paths.append(p)
        written[case.key] = paths
        print(f"  {case.label:22s} day {worst + 1}: "
              f"{rows[-1]['before']:.4f} -> {rows[-1]['after']:.4f}")

    p = args.output_dir / "summary.html"
    summary_figure(rows).write_html(p, include_plotlyjs="cdn")
    index = build_index(args.output_dir, written, rows)
    print(f"\nRendered {len(CASES)} hazards, "
          f"{sum(len(v) for v in written.values()) + 1} figures + index")
    print(f"Open: file://{index.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
