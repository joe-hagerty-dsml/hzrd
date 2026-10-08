"""Salt spray's DRY chloride flux against NADP TDep.

``validate_salt_spray_nadp.py`` compares the model's wet flux with NTN's
measured wet deposition and says plainly what it cannot reach: NTN collects
precipitation and measures no dry fallout at all, so the dry maximum was
scaled by the wet maximum's factor purely to preserve the model's own
partition - a parameter carried with no evidence behind it. This closes that.

Three quantities are tested, and the third is the one that matters most:

1.  **Dry magnitude.** Modelled against TDep's ``cl_dw`` surface, in the same
    mg/m2/day. The dry maximum scales this flux strictly linearly, so the
    calibrated value solves in closed form as the ratio of medians rather than
    needing a search.
2.  **Total magnitude.** ``cl_tw`` is what ISO 9223 actually asks for, so the
    sum of the model's two arms is checked against it as well. Getting dry and
    wet individually right and their sum wrong would mean the partition had
    been traded against the magnitude.
3.  **The PARTITION.** ``cl_dwpct`` gives dry deposition as a percentage of
    total directly. A model can match the total flux exactly while splitting
    it the wrong way between the two arms, and the split is what drives the
    surface-load recursion - dry salt accumulates, wet salt arrives with the
    rain that washes it off. No magnitude test can see this.

What this comparison is NOT
---------------------------
**TDep's dry surface is CMAQ output, bias-adjusted toward CASTNET.** So this
is partly a model-against-model comparison and is a weaker test than the NTN
wet one, which is against a direct measurement. It is reported as such.

The one direct measurement of dry chloride brackets it from below rather than
replacing it. CASTNET's filter pack catches *particulate* chloride and
undersamples the coarse mode that carries most sea-salt mass; measured at 74
sites in 2019, TDep dry runs 3.8x CASTNET's inland and 13.2x within 25 km of
the coast, the multiple growing toward the coast exactly as coarse-mode
blindness predicts. Chloride in that aerosol is also 64.7 % depleted against
sodium at the median, because sea-salt chloride volatilises as HCl which no
particulate filter catches. So the truth sits at or above TDep, and the
calibration below should be read as moving the dry maximum from *no evidence*
onto the best available reference - not as a measurement of it.

Usage::

    python examples/validate_salt_spray_tdep.py [--year 2019] [--cells 180]
                                                [--calibrate]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from validate_salt_spray_nadp import (
    CACHE,
    fit_decay_length_km,
    prepare,
    score,
    spearman,
)

from hazard_platform.sources import tdep as T
from hazard_platform.sources.nadp import (
    CHLORIDE,
    fetch_deposition_grid,
)

logger = logging.getLogger(__name__)

OUTPUT = Path(__file__).parent / "demo_outputs" / "salt_spray_tdep_validation"
TDEP_CACHE = (
    Path(__file__).parent / "demo_outputs" / "cache" / "validation" / "tdep"
)


def attach_observations(frame: pd.DataFrame, year: int) -> pd.DataFrame:
    """Add TDep dry, wet, total and dry-percentage columns to the cells.

    The georeferencing is cross-checked against NADP's NTN wet grid before any
    value is used. A mis-projected grid does not fail, it returns plausible
    numbers for the wrong places, and every conclusion below would inherit
    that silently.
    """
    lat = frame["centroid_lat"].to_numpy(dtype=np.float64)
    lon = frame["centroid_lon"].to_numpy(dtype=np.float64)

    wet_grid = T.fetch_tdep_grid(T.CHLORIDE_WET, year, cache_dir=TDEP_CACHE)
    ntn = fetch_deposition_grid(CHLORIDE, year, cache_dir=CACHE)
    stats = T.cross_check_against_ntn(wet_grid, ntn, lat, lon)
    logger.info(
        "TDep georeferencing cross-check vs NTN: %d points, log r = %.4f, "
        "median ratio %.4f",
        int(stats["points"]), stats["log_correlation"], stats["median_ratio"],
    )

    out = frame.copy()
    out["observed_tdep_wet"] = T.mg_m2_day(wet_grid.sample_points(lat, lon))
    for name, variable in (
        ("observed_tdep_dry", T.CHLORIDE_DRY),
        ("observed_tdep_total", T.CHLORIDE_TOTAL),
    ):
        grid = T.fetch_tdep_grid(variable, year, cache_dir=TDEP_CACHE)
        out[name] = T.mg_m2_day(grid.sample_points(lat, lon))
    pct = T.fetch_tdep_grid(T.CHLORIDE_DRY_PERCENT, year, cache_dir=TDEP_CACHE)
    out["observed_dry_percent"] = pct.sample_points(lat, lon)

    # dry + wet == total is TDep's own internal identity. Checking it here
    # catches a sampling bug - three grids read at different pixels - that
    # would otherwise look like a real disagreement about the partition.
    trio = out[["observed_tdep_dry", "observed_tdep_wet", "observed_tdep_total"]]
    good = trio.notna().all(axis=1) & (trio["observed_tdep_total"] > 0)
    if good.any():
        residual = (
            (trio.loc[good, "observed_tdep_dry"]
             + trio.loc[good, "observed_tdep_wet"]
             - trio.loc[good, "observed_tdep_total"]).abs()
            / trio.loc[good, "observed_tdep_total"]
        ).max()
        if residual > 1e-4:
            raise RuntimeError(
                f"TDep dry + wet does not equal total (max relative residual "
                f"{residual:.2e}); the three grids are not being sampled at "
                "the same pixels",
            )
    return out.dropna(subset=["observed_tdep_dry", "observed_tdep_total"])


def report(frame: pd.DataFrame, year: int, *, label: str = "shipped") -> pd.DataFrame:
    """Print the three measurements and return them as one row."""
    distance = frame["distance_to_coast_km"].to_numpy(dtype=np.float64)
    model_dry = frame["model_dry"].to_numpy(dtype=np.float64)
    model_total = (frame["model_dry"] + frame["model_wet"]).to_numpy(float)
    observed_dry = frame["observed_tdep_dry"].to_numpy(dtype=np.float64)
    observed_total = frame["observed_tdep_total"].to_numpy(dtype=np.float64)

    dry_ratio = pd.Series(model_dry / observed_dry).replace(
        [np.inf, -np.inf], np.nan,
    ).dropna()
    total_ratio = pd.Series(model_total / observed_total).replace(
        [np.inf, -np.inf], np.nan,
    ).dropna()
    model_percent = 100.0 * model_dry / np.maximum(model_total, 1e-12)
    observed_percent = frame["observed_dry_percent"].to_numpy(dtype=np.float64)

    obs_length, obs_r = fit_decay_length_km(distance, observed_dry)
    model_length, model_r = fit_decay_length_km(distance, model_dry)

    print(f"\n{'=' * 72}")
    print(f"salt spray DRY chloride vs NADP TDep, {year}, {len(frame)} cells "
          f"[{label}]")
    print("=" * 72)
    print("\n1. DRY MAGNITUDE  (mg/m2/day)")
    print(f"   observed  median {np.nanmedian(observed_dry):10.4f}   "
          f"range {np.nanmin(observed_dry):.4f} .. {np.nanmax(observed_dry):.4f}")
    print(f"   modelled  median {np.nanmedian(model_dry):10.4f}   "
          f"range {np.nanmin(model_dry):.4f} .. {np.nanmax(model_dry):.4f}")
    print(f"   model/observed  median {dry_ratio.median():.3g}   "
          f"p10 {dry_ratio.quantile(0.10):.3g}   "
          f"p90 {dry_ratio.quantile(0.90):.3g}")
    print("\n2. TOTAL MAGNITUDE  (what ISO 9223 asks for)")
    print(f"   observed  median {np.nanmedian(observed_total):10.4f}")
    print(f"   modelled  median {np.nanmedian(model_total):10.4f}")
    print(f"   model/observed  median {total_ratio.median():.3g}")
    print("\n3. PARTITION  (dry as % of total - no magnitude test sees this)")
    print(f"   observed  median {np.nanmedian(observed_percent):6.1f} %")
    print(f"   modelled  median {np.nanmedian(model_percent):6.1f} %")
    print("\n4. GRADIENT AND DECAY")
    print(f"   Spearman(model_dry, observed_dry) = "
          f"{spearman(model_dry, observed_dry):+.3f}")
    print(f"   observed  L = {obs_length:8.1f} km   (log-fit r = {obs_r:.3f})")
    print(f"   modelled  L = {model_length:8.1f} km   (log-fit r = {model_r:.3f})")

    return pd.DataFrame([{
        "year": year, "label": label, "cells": len(frame),
        "dry_median_ratio": float(dry_ratio.median()),
        "dry_ratio_p10": float(dry_ratio.quantile(0.10)),
        "dry_ratio_p90": float(dry_ratio.quantile(0.90)),
        "total_median_ratio": float(total_ratio.median()),
        "observed_dry_percent": float(np.nanmedian(observed_percent)),
        "model_dry_percent": float(np.nanmedian(model_percent)),
        "spearman_dry": spearman(model_dry, observed_dry),
        "observed_decay_km": obs_length, "model_decay_km": model_length,
        "observed_dry_median": float(np.nanmedian(observed_dry)),
        "model_dry_median": float(np.nanmedian(model_dry)),
    }])


def solve_dry_maximum(frame: pd.DataFrame, current_max: float) -> float:
    """The dry maximum that puts the median model/observed ratio at 1.

    ``dry_deposition`` is ``F_max * C * velocity_factor``, strictly linear in
    ``F_max``, so this is exact rather than a search - and that linearity is
    asserted in the tests, because solving in closed form against a kernel
    that had become non-linear would silently return the wrong answer.
    """
    ratio = pd.Series(
        frame["model_dry"].to_numpy(dtype=np.float64)
        / frame["observed_tdep_dry"].to_numpy(dtype=np.float64),
    ).replace([np.inf, -np.inf], np.nan).dropna()
    if ratio.empty or ratio.median() <= 0:
        raise RuntimeError("no usable model/observed ratios to solve from")
    return float(current_max / ratio.median())


def main() -> None:
    """Score the dry arm, and optionally solve its maximum."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, default=2019)
    parser.add_argument("--cells", type=int, default=180)
    parser.add_argument(
        "--calibrate", action="store_true",
        help="solve the dry maximum and re-score with it",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)

    context, cells, year = prepare(args.year, args.cells)
    frame = attach_observations(score(context, cells, year).frame, year)
    rows = [report(frame, year)]

    if args.calibrate:
        from hazard_platform.hazards.salt_spray.config import (
            SaltSprayHazardModelConfig,
        )

        shipped = SaltSprayHazardModelConfig()
        solved = solve_dry_maximum(frame, shipped.deposition.max_dry_flux_mg_m2_day)
        print(f"\nsolved dry maximum: "
              f"{shipped.deposition.max_dry_flux_mg_m2_day:.1f} -> {solved:.2f} "
              f"mg/m2/day")
        tuned = shipped.model_copy(deep=True)
        tuned.deposition.max_dry_flux_mg_m2_day = solved
        retuned = attach_observations(
            score(context, cells, year, config=tuned).frame, year,
        )
        rows.append(report(retuned, year, label=f"dry_max={solved:.2f}"))
        retuned.to_parquet(OUTPUT / "cells.parquet")
    else:
        frame.to_parquet(OUTPUT / "cells.parquet")

    scores = pd.concat(rows, ignore_index=True)
    scores.to_csv(OUTPUT / "scores.csv", index=False)
    print(f"\nwrote {OUTPUT / 'scores.csv'}")


if __name__ == "__main__":
    main()
