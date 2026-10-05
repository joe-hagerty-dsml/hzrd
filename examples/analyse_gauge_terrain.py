"""Does cell-scale terrain explain which basins respond to rain?

The question the county-level fits could not ask
------------------------------------------------

Every county-level fit in ``fit_terrain_v2.py`` aggregates terrain over the
footprint its label describes - a median of 50 km - and that aggregation
destroys what the high-fidelity DEM measures. Per H3 res-9 cell, hillslope
position, direction, routed flow and total curvature each carry over 99 % of
their variance independently of elevation and slope; per county,
``heat_load_index`` turns out to be 97.9 % latitude. A null result at county
scale is a statement about label resolution, not about terrain.

The stream gauges are the one observed outcome here defined at cell scale: 333
H3 res-9 cells, each with its own daily high-flow label.

Why not simply score terrain against the gauge label
----------------------------------------------------

Because it cannot work, and knowing why saves a run. The streamflow validation
scores **within each gauge** and averages - and a static per-cell value is
constant within a gauge, so it cannot change that gauge's ranking of days at
all. Worse, the label is each gauge's own 95th-percentile exceedance, which
equalises the base rate across gauges by construction (0.049 to 0.052 over 31
Rhode Island gauges). The design deliberately removes both channels a static
predictor could use.

What terrain CAN explain is the thing that differs *between* basins: how
sharply each one converts rain into high flow. So this script measures, per
gauge:

**flashiness** - the slope of a logistic of ``high_flow`` on same-day
precipitation, fitted on that gauge alone. A steep slope is a basin that spikes
on a given rainfall; a shallow one is a basin that absorbs it.

**model skill** - the AUC of the shipped flood index on that gauge. If terrain
explains where the model does badly, it says what the model is missing.

and then asks whether cell-scale terrain explains either, across gauges. The
unit of analysis is the gauge, so n is 333 rather than 122 332, and the
blocking is by state.

Usage::

    python examples/analyse_gauge_terrain.py
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from hazard_platform.validation import metrics as M

logger = logging.getLogger(__name__)

DEMO = Path(__file__).parent / "demo_outputs"
GAUGE_SAMPLE = DEMO / "flood_streamflow_validation" / "gauge_days.parquet"
GAUGE_TERRAIN = DEMO / "terrain_v2" / "gauge_terrain_10m.parquet"
OUTPUT = DEMO / "terrain_v2"

#: Minimum high-flow days a gauge needs before its flashiness or skill is
#: estimated. Below this the per-gauge fit is noise with a number attached.
MIN_EVENTS = 10

#: Terrain parameters tested, with the direction each is expected to push
#: flashiness. Pre-registered, as in ``fit_terrain_v2``: a sign chosen after
#: seeing the correlation is a fitted sign.
FLASHINESS_EXPECTATION: dict[str, tuple[int, str]] = {
    "hand_m": (-1, "a cell near its channel spikes; one 40 m above it does not"),
    "twi": (+1, "a convergent, saturation-prone cell sheds rain as runoff"),
    "slope_deg": (+1, "steep ground routes rain to the channel before it infiltrates"),
    "slope_max_deg": (+1, "as above"),
    "flow_accumulation": (+1, "more upslope area delivers more water per mm"),
    "spi": (+1, "stream power marks the reaches that flash"),
    "plan_curvature": (+1, "convergent ground concentrates flow"),
    "profile_curvature": (+1, "convex ground accelerates it off the hillslope"),
    "tpi_150m": (-1, "a valley-bottom cell receives; a ridge cell does not"),
    "elevation_m": (0, "no first-principles link to flashiness per mm of rain"),
    "roughness_m": (-1, "rough ground detains overland flow"),
    "vrm": (-1, "ruggedness detains, as above"),
    "northness": (0, "no flashiness mechanism"),
    "heat_load_index": (0, "97.9 % latitude at county scale; no flashiness mechanism"),
}


#: Lags, in days, at which each gauge's rainfall response is measured.
#:
#: Measuring at lag 0 only was wrong, and the streamflow harness said so before
#: this script existed: "Rainfall becomes runoff with a delay set by basin size
#: and routing. A same-day comparison is a guess about that delay." The
#: measured consequence, median same-day response by state:
#:
#: ======  =====================  ===============
#: state   median lag-0 response   negative share
#: ======  =====================  ===============
#: RI             -0.015                56 %
#: MA             -0.007                53 %
#: CO              0.113                38 %
#: KS              0.423                 0 %
#: AL              0.472                17 %
#: ======  =====================  ===============
#:
#: New England came out *negative* - not the snowmelt West, as the obvious
#: guess would have it. Those basins are slow and groundwater-fed, so same-day
#: rain is the wrong predictor for them, and a lag-0 statistic reads their
#: response as absent rather than as delayed.
#:
#: Which makes the **lag itself** the better terrain hypothesis, and a sharper
#: one than response magnitude: how many days a basin takes to convert rain
#: into high flow is close to a definition of its routing, and routing is what
#: slope, HAND and the wetness index describe.
RESPONSE_LAGS: tuple[int, ...] = (0, 1, 2, 3, 4, 5)

#: Largest absolute logistic slope treated as a converged fit. A response of 10
#: per standard deviation of rainfall is already a step function; the failures
#: seen were -308.65 and -14.9, which are separation rather than hydrology.
MAX_PLAUSIBLE_SLOPE = 10.0

#: Expected direction for the **lag** at which a basin peaks.
LAG_EXPECTATION: dict[str, tuple[int, str]] = {
    "hand_m": (+1, "a cell far above its channel routes water there slowly"),
    "twi": (-1, "a convergent, already-wet cell responds at once"),
    "slope_deg": (-1, "steep ground delivers rain to the channel sooner"),
    "slope_max_deg": (-1, "as above"),
    "flow_accumulation": (+1, "a larger contributing area takes longer to drain"),
    "tpi_150m": (+1, "a ridge cell has further to route than a valley floor"),
    "roughness_m": (+1, "rough ground detains overland flow and delays it"),
    "vrm": (+1, "ruggedness detains, as above"),
    "plan_curvature": (-1, "convergent ground concentrates flow quickly"),
    "profile_curvature": (-1, "convex ground accelerates it off the hillslope"),
    "spi": (-1, "high stream power is a fast-responding reach"),
    "elevation_m": (0, "no first-principles link to response time"),
    "northness": (0, "no routing mechanism"),
    "heat_load_index": (0, "no routing mechanism"),
}


def logistic_slope(precipitation: np.ndarray, label: np.ndarray) -> float:
    """Slope of a one-variable logistic of ``label`` on ``precipitation``.

    Fitted by Newton-Raphson on the two-parameter problem, which is small
    enough to be stable without a solver. Returns NaN where the fit cannot be
    identified - no events, no variation in the predictor, or separation.

    Separation has to be detected rather than hoped away: an unguarded version
    of this returned **-308.65** on one Colorado gauge and -14.9 on a
    Californian one, and those two outliers alone were enough to flatten every
    correlation computed downstream. Both non-convergence and an implausible
    magnitude now return NaN; see :data:`MAX_PLAUSIBLE_SLOPE`.
    """
    x = np.asarray(precipitation, dtype=np.float64)
    y = np.asarray(label, dtype=np.float64)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if y.sum() < 1 or y.sum() == y.size or x.std() == 0.0:
        return float("nan")
    # Standardised so the slope is per standard deviation of rainfall, which
    # makes it comparable between gauges in different climates.
    x = (x - x.mean()) / x.std()
    beta = np.zeros(2)
    design = np.column_stack([np.ones(x.size), x])
    converged = False
    for _ in range(100):
        eta = design @ beta
        prob = 1.0 / (1.0 + np.exp(-np.clip(eta, -30.0, 30.0)))
        weight = prob * (1.0 - prob)
        if weight.sum() < 1e-10:
            return float("nan")
        gradient = design.T @ (y - prob)
        hessian = design.T @ (design * weight[:, None])
        try:
            step = np.linalg.solve(hessian + 1e-6 * np.eye(2), gradient)
        except np.linalg.LinAlgError:
            return float("nan")
        # Damp a step that would throw the fit across the likelihood, which is
        # what separation does on the very first iteration.
        largest = float(np.abs(step).max())
        if largest > 2.0:
            step = step * (2.0 / largest)
        beta = beta + step
        if not np.isfinite(beta).all():
            return float("nan")
        if largest < 1e-8:
            converged = True
            break
    if not converged or abs(float(beta[1])) > MAX_PLAUSIBLE_SLOPE:
        return float("nan")
    return float(beta[1])


def best_lag_response(
    precipitation: np.ndarray,
    label: np.ndarray,
    *,
    lags: tuple[int, ...] = RESPONSE_LAGS,
) -> tuple[float, float]:
    """Strongest rainfall response across ``lags``, and the lag it occurs at.

    ``label[t]`` is regressed on ``precipitation[t - lag]``, so a positive lag
    asks whether rain some days earlier predicts today's high flow. Returns
    ``(peak_response, peak_lag)``, both NaN if no lag gives a converged fit.

    The lag is the quantity worth testing against terrain; see
    :data:`RESPONSE_LAGS`.
    """
    best, best_lag = float("nan"), float("nan")
    for lag in lags:
        shifted = (
            precipitation if lag == 0
            else np.concatenate([np.full(lag, np.nan), precipitation[:-lag]])
        )
        slope = logistic_slope(shifted, label)
        if np.isfinite(slope) and (not np.isfinite(best) or slope > best):
            best, best_lag = slope, float(lag)
    return best, best_lag


def per_gauge_response(frame: pd.DataFrame) -> pd.DataFrame:
    """Flashiness and model skill per gauge cell."""
    rows = []
    for cell, part in frame.groupby("h3_index_res9"):
        events = int(part["high_flow"].sum())
        if events < MIN_EVENTS:
            continue
        ordered = part.sort_values("date")
        peak, peak_lag = best_lag_response(
            ordered["precipitation"].to_numpy(dtype=float),
            ordered["high_flow"].to_numpy(dtype=float),
        )
        rows.append({
            "h3_index_res9": cell,
            "state": part["state"].iloc[0],
            "gauge_days": len(part),
            "events": events,
            "event_rate": float(part["high_flow"].mean()),
            "flashiness": logistic_slope(
                ordered["precipitation"].to_numpy(),
                ordered["high_flow"].to_numpy(),
            ),
            "peak_response": peak,
            "peak_lag_days": peak_lag,
            "model_auc": M.roc_auc(
                part["high_flow"], part["flood__flood_hazard_index"],
            ),
            "precip_auc": M.roc_auc(part["high_flow"], part["precipitation"]),
        })
    columns = [
        "h3_index_res9", "state", "gauge_days", "events", "event_rate",
        "flashiness", "peak_response", "peak_lag_days", "model_auc",
        "precip_auc",
    ]
    # An empty result keeps its columns. Returning a bare DataFrame() instead
    # makes every downstream reference a KeyError on the column name, which
    # reads as "the column is missing" rather than "no gauge qualified".
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=columns)


def explain(
    frame: pd.DataFrame, response: str, parameters: dict[str, tuple[int, str]],
) -> pd.DataFrame:
    """Correlate each terrain parameter with a per-gauge response.

    Reports the correlation, whether its sign matches the pre-registered
    expectation, and a state-blocked partial correlation - the within-state
    correlation averaged over states, which removes the between-state
    geography that a raw correlation across 10 states would otherwise pick up.
    """
    rows = []
    target = frame[response].to_numpy(dtype=float)
    for column, (expected, reason) in parameters.items():
        if column not in frame.columns or expected == 0:
            continue
        values = frame[column].to_numpy(dtype=float)
        keep = np.isfinite(values) & np.isfinite(target)
        if keep.sum() < 20 or np.nanstd(values[keep]) == 0:
            continue
        overall = float(np.corrcoef(values[keep], target[keep])[0, 1])
        within = []
        for _, part in frame[keep].groupby("state"):
            v = part[column].to_numpy(dtype=float)
            t = part[response].to_numpy(dtype=float)
            good = np.isfinite(v) & np.isfinite(t)
            if good.sum() >= 8 and np.nanstd(v[good]) > 0 and np.nanstd(t[good]) > 0:
                within.append(float(np.corrcoef(v[good], t[good])[0, 1]))
        rows.append({
            "parameter": column,
            "expected_sign": expected,
            "r": overall,
            "sign_as_expected": bool(np.sign(overall) == expected),
            "r_within_state": float(np.mean(within)) if within else float("nan"),
            "states": len(within),
            "n": int(keep.sum()),
            "reason": reason,
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.reindex(
        out["r"].abs().sort_values(ascending=False).index,
    ).reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    """Measure per-gauge response and test whether cell-scale terrain explains it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-events", type=int, default=MIN_EVENTS)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    for path in (GAUGE_SAMPLE, GAUGE_TERRAIN):
        if not path.exists():
            print(f"missing {path}")
            return 1
    gauge_days = pd.read_parquet(GAUGE_SAMPLE)
    terrain = pd.read_parquet(GAUGE_TERRAIN)

    response = per_gauge_response(gauge_days)
    joined = response.merge(
        terrain.drop(columns=["state"], errors="ignore"),
        on="h3_index_res9", how="inner",
    )
    print(
        f"\n{len(joined)} gauge cells with >= {args.min_events} high-flow days "
        f"and measured terrain, across {joined['state'].nunique()} states",
    )
    print(
        f"  flashiness (logistic slope per sd of rainfall): "
        f"{joined['flashiness'].min():.2f} to {joined['flashiness'].max():.2f}, "
        f"median {joined['flashiness'].median():.2f}",
    )
    print(
        f"  model AUC per gauge: {joined['model_auc'].min():.3f} to "
        f"{joined['model_auc'].max():.3f}, median {joined['model_auc'].median():.3f}",
    )
    print(
        f"  precipitation AUC per gauge: median {joined['precip_auc'].median():.3f}",
    )

    results: dict[str, object] = {
        "gauges": len(joined),
        "states": int(joined["state"].nunique()),
    }
    print(
        f"  peak response across lags {RESPONSE_LAGS}: median "
        f"{joined['peak_response'].median():.2f}; peak lag median "
        f"{joined['peak_lag_days'].median():.1f} days",
    )
    by_state = joined.groupby("state")["peak_lag_days"].median().sort_values()
    print(
        "  median peak lag by state: "
        + ", ".join(f"{state} {lag:.1f}" for state, lag in by_state.items()),
    )
    for response_name in (
        "peak_lag_days", "peak_response", "flashiness", "model_auc",
    ):
        print(f"\nDoes cell-scale terrain explain {response_name}?")
        print("-" * 78)
        expectation = (
            LAG_EXPECTATION if response_name == "peak_lag_days"
            else FLASHINESS_EXPECTATION
        )
        table = explain(joined, response_name, expectation)
        if table.empty:
            print("  nothing measurable")
            continue
        print(
            table[[
                "parameter", "expected_sign", "r", "sign_as_expected",
                "r_within_state", "states", "n",
            ]].round(3).to_string(index=False),
        )
        results[response_name] = table.to_dict(orient="records")

    print(
        "\nRead the within-state column, not the raw one: a correlation across "
        "ten states\npicks up the geography that separates them. A parameter "
        "whose sign disagrees with\nits pre-registered expectation is evidence "
        "against the mechanism, not for it.",
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "gauge_terrain_analysis.json"
    path.write_text(json.dumps(results, indent=2, default=float))
    joined.to_parquet(OUTPUT / "gauge_response.parquet", index=False)
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
