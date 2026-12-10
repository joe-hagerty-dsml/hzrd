"""Salt spray against observed NADP wet chloride deposition.

This is a different and stronger kind of validation than the event-based
harnesses. Those ask whether a dimensionless index *ranks* days correctly, and
can only ever report rank statistics. Here the model emits an absolute
physical flux - chloride in mg/m2/day - and NADP's National Trends Network
measures that same quantity on the same units, so the comparison tests
magnitude, not just ordering. A model can rank perfectly and still be wrong by
a factor of fifty; only this test can see that.

Three things are measured:

1.  **Magnitude.** The ratio of modelled to observed flux, as a distribution
    over cells. A median ratio near 1 means the physics is calibrated; far
    from 1 means it is not, no matter how good the correlation.
2.  **Spatial gradient.** Spearman correlation across cells spanning the coast
    to several hundred km inland. Sea-salt deposition falls off steeply with
    distance from the ocean, and reproducing that falloff is the model's main
    spatial claim.
3.  **Decay length.** An exponential fit of observed flux against measured
    distance to coast, compared with the model's configured
    ``coastal_lambda_per_km``. This turns the observation into a calibration
    target rather than just a score.

Two scope limits are stated rather than hidden. NTN is a **wet-only** network:
it collects precipitation, not dry fallout, so the observation is compared
against the model's ``chloride_wet_mg_m2_day`` and says nothing about the dry
flux. ``validate_salt_spray_tdep.py`` covers that arm against NADP's TDep
surfaces, and it corrected a claim this file used to make: the dry flux is
NOT "the larger term near the coast". TDep puts dry at **5.5 %** of total
chloride on this very transect, against the shipped model's 58 %, and
calibrating it cut ``max_dry_flux_mg_m2_day`` 60.0 -> 4.73. The wet arm below
is unaffected - bitwise identical - because the two maxima scale independently.

And NTN sites are inland by design, sited away from local sources, so the very
near-shore end of the gradient is thinly sampled.

Usage::

    python examples/validate_salt_spray_nadp.py [--year 2019] [--cells 180]
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

import h3

from hazard_platform.orchestration.state_bbox import StateBBox
from hazard_platform.sources.base import ReadRequest
from hazard_platform.sources.cache import SourceCache
from hazard_platform.sources.coastline import (
    assert_ocean_only,
    fetch_coastline,
)
from hazard_platform.sources.gridmet import GridMETReader
from hazard_platform.sources.nadp import (
    CHLORIDE,
    chloride_mg_m2_day,
    fetch_deposition_grid,
)

logger = logging.getLogger(__name__)

OUTPUT = Path(__file__).parent / "demo_outputs" / "salt_spray_nadp_validation"
CACHE = Path(__file__).parent / "demo_outputs" / "cache" / "sources"

#: Southern New England plus a long inland reach, so one met fetch spans the
#: whole coast-to-interior gradient the model is being asked to reproduce.
REGION = StateBBox(
    code="NEtransect", name="New England coast-to-interior transect",
    fips="99", min_lat=40.8, max_lat=42.6,
    min_lon=-76.4, max_lon=-69.8, area_km2=0.0,
)


@dataclass
class Comparison:
    """Modelled and observed chloride flux over one set of cells."""

    frame: pd.DataFrame
    year: int

    @property
    def ratio(self) -> pd.Series:
        """Modelled / observed wet chloride flux, per cell."""
        return self.frame["model_wet"] / self.frame["observed_wet"]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation, ties averaged."""
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denominator = float(np.sqrt((ra**2).sum() * (rb**2).sum()))
    return float((ra * rb).sum() / denominator) if denominator > 0 else float("nan")


def fit_decay_length_km(
    distance_km: np.ndarray, flux: np.ndarray,
) -> tuple[float, float]:
    """Fit ``flux = A*exp(-d/L)``, returning ``(L_km, r_of_the_log_fit)``.

    Fitted in log space, which is where an exponential is linear. Only
    strictly positive fluxes can enter: ``log`` of a zero or a NaN would
    silently drop or poison the fit.
    """
    usable = np.isfinite(distance_km) & np.isfinite(flux) & (flux > 0)
    if usable.sum() < 3:
        return float("nan"), float("nan")
    d = distance_km[usable]
    y = np.log(flux[usable])
    slope, intercept = np.polyfit(d, y, 1)
    predicted = slope * d + intercept
    ss_residual = float(((y - predicted) ** 2).sum())
    ss_total = float(((y - y.mean()) ** 2).sum())
    r = float(np.sqrt(max(0.0, 1.0 - ss_residual / ss_total)))
    # A positive slope means flux RISES inland, which is not a decay at all.
    length = float(-1.0 / slope) if slope < 0 else float("nan")
    return length, r


def prepare(year: int, n_cells: int) -> tuple:
    """Met, cells and the NADP observation - everything that is not the model.

    Separated from :func:`score` so a calibration sweep pays the download and
    the coastline computation once instead of once per candidate parameter set.
    """
    import generate_all_hazards as G

    from hazard_platform.config.loader import load_domain_config

    cache = SourceCache(CACHE)
    start = pd.Timestamp(f"{year}-01-01").date()
    end = pd.Timestamp(f"{year}-12-31").date()

    logger.info("gridMET over the transect...")
    met = GridMETReader(cache=cache).read(
        ReadRequest(state=REGION, start=start, end=end),
    )
    points = met[["centroid_lat", "centroid_lon"]].drop_duplicates().reset_index(
        drop=True,
    )
    logger.info("%d gridMET cells in the transect", len(points))

    logger.info("coastline...")
    coast = fetch_coastline(
        cache_dir=CACHE,
        bbox=(REGION.min_lat, REGION.max_lat, REGION.min_lon, REGION.max_lon),
    )
    assert_ocean_only(coast)
    lat = points["centroid_lat"].to_numpy(dtype=np.float64)
    lon = points["centroid_lon"].to_numpy(dtype=np.float64)
    points["distance_to_coast_km"] = coast.distance_km(lat, lon)
    points["coast_bearing_deg"] = coast.bearing_deg(lat, lon)

    logger.info("NADP %s %d...", CHLORIDE, year)
    grid = fetch_deposition_grid(CHLORIDE, year, cache_dir=CACHE)
    points["observed_wet"] = chloride_mg_m2_day(grid.sample_points(lat, lon))

    # Keep cells with an observation, then spread the retained cells evenly
    # across the distance range rather than taking the first N - gridMET
    # cells arrive in row-major order, so a head slice would be one latitude
    # band and would carry almost no gradient at all.
    points = points[np.isfinite(points["observed_wet"])].reset_index(drop=True)
    if len(points) > n_cells:
        order = points["distance_to_coast_km"].to_numpy().argsort()
        picked = order[np.linspace(0, len(order) - 1, n_cells).astype(int)]
        points = points.iloc[np.sort(picked)].reset_index(drop=True)
    logger.info("%d cells with a NADP observation", len(points))

    points["h3_index_res9"] = [
        h3.latlng_to_cell(float(a), float(o), 9)
        for a, o in zip(points["centroid_lat"], points["centroid_lon"], strict=True)
    ]
    met = met.merge(
        points[["centroid_lat", "centroid_lon", "h3_index_res9",
                "distance_to_coast_km", "coast_bearing_deg"]],
        on=["centroid_lat", "centroid_lon"], how="inner",
    )
    # Salt spray runs the wind pipeline internally for its whitecap term, and
    # that pipeline keys on `timestamp` while gridMET supplies `date`. Worth
    # naming the consequence as well as the fix: gridMET is DAILY, so the wind
    # model sees one record per day where it is written for hourly input. Its
    # gust and whitecap terms are therefore damped, which biases the modelled
    # flux LOW - so a median ratio below 1 here is partly this, not only the
    # physics.
    met["timestamp"] = pd.to_datetime(met["date"])

    cells = points.copy()
    cells["grid_cell_id"] = [f"c{i}" for i in range(len(cells))]
    cells["h3_res7"] = [h3.cell_to_parent(c, 7) for c in cells["h3_index_res9"]]
    cells["h3_res8"] = [h3.cell_to_parent(c, 8) for c in cells["h3_index_res9"]]

    ctx = G.RunContext(
        grid=cells, met=met, domain=load_domain_config(G.DOMAIN_CONFIG),
        start=start, end=end,
    )
    return ctx, cells, year


def score(
    ctx: object, cells: pd.DataFrame, year: int, config: object = None,
) -> Comparison:
    """Run salt spray over prepared inputs and pair it with the observation.

    ``config`` overrides the shipped defaults, which is what lets the same
    comparison be reused as a calibration objective.
    """
    import generate_all_hazards as G

    from hazard_platform.hazards.salt_spray.pipeline import SaltSprayHazardPipeline
    from hazard_platform.hazards.wind.pipeline import WindHazardPipeline

    if config is None:
        runner = {spec.key: spec.runner for spec in G.HAZARDS}["salt_spray"]
        gold = runner(ctx)
    else:
        # The wind pipeline is upstream of every swept parameter, so running it
        # once per candidate would double the sweep's cost for an identical
        # result. Cached on the context object it was computed from.
        wind_gold = getattr(ctx, "_cached_wind_gold", None)
        if wind_gold is None:
            wind_gold = WindHazardPipeline().run(ctx.met, G._wind_support(ctx.grid))
            ctx._cached_wind_gold = wind_gold
        gold = SaltSprayHazardPipeline(config).run(
            ctx.met, G._salt_spray_support(ctx.grid), wind_gold_df=wind_gold,
        )

    wet_col = "chloride_wet_mg_m2_day"
    dry_col = "chloride_dry_mg_m2_day"
    annual = gold.groupby("h3_index_res9")[[wet_col, dry_col]].mean()
    merged = cells.set_index("h3_index_res9").join(annual, how="inner")
    merged = merged.rename(
        columns={wet_col: "model_wet", dry_col: "model_dry"},
    ).reset_index()
    return Comparison(frame=merged, year=year)


def report(comparison: Comparison) -> pd.DataFrame:
    """Print the three measurements and return them as a frame."""
    frame = comparison.frame
    ratio = comparison.ratio.replace([np.inf, -np.inf], np.nan).dropna()
    d = frame["distance_to_coast_km"].to_numpy(dtype=np.float64)
    model = frame["model_wet"].to_numpy(dtype=np.float64)
    observed = frame["observed_wet"].to_numpy(dtype=np.float64)

    rho = spearman(model, observed)
    obs_length, obs_r = fit_decay_length_km(d, observed)
    model_length, model_r = fit_decay_length_km(d, model)

    near = frame[d <= 25.0]
    far = frame[d >= 150.0]

    print(f"\n{'=' * 72}")
    print(f"salt spray vs NADP NTN wet chloride, {comparison.year}, "
          f"{len(frame)} cells")
    print("=" * 72)
    print("\n1. MAGNITUDE  (absolute flux, mg/m2/day - the test a rank "
          "statistic cannot do)")
    print(f"   observed  median {np.nanmedian(observed):10.4f}   "
          f"range {np.nanmin(observed):.4f} .. {np.nanmax(observed):.4f}")
    print(f"   modelled  median {np.nanmedian(model):10.4f}   "
          f"range {np.nanmin(model):.4f} .. {np.nanmax(model):.4f}")
    if len(ratio):
        print(f"   model/observed  median {ratio.median():.3g}   "
              f"p10 {ratio.quantile(0.10):.3g}   p90 {ratio.quantile(0.90):.3g}")
    print("\n2. SPATIAL GRADIENT")
    print(f"   Spearman(model, observed) over cells = {rho:+.3f}")
    if len(near) and len(far):
        print(f"   coast (<=25 km, n={len(near)}) vs inland "
              f"(>=150 km, n={len(far)}) contrast:")
        print(f"     observed  {near['observed_wet'].median():.4f} -> "
              f"{far['observed_wet'].median():.4f}  "
              f"(x{near['observed_wet'].median() / max(far['observed_wet'].median(), 1e-12):.2f})")
        print(f"     modelled  {near['model_wet'].median():.4f} -> "
              f"{far['model_wet'].median():.4f}  "
              f"(x{near['model_wet'].median() / max(far['model_wet'].median(), 1e-12):.2f})")
    print("\n3. DECAY LENGTH  (exponential fit vs measured distance to coast)")
    print(f"   observed  L = {obs_length:8.1f} km   (log-fit r = {obs_r:.3f})")
    print(f"   modelled  L = {model_length:8.1f} km   (log-fit r = {model_r:.3f})")

    return pd.DataFrame([{
        "year": comparison.year, "cells": len(frame),
        "spearman": rho,
        "median_ratio": float(ratio.median()) if len(ratio) else float("nan"),
        "observed_median": float(np.nanmedian(observed)),
        "model_median": float(np.nanmedian(model)),
        "observed_decay_km": obs_length, "model_decay_km": model_length,
        "observed_log_r": obs_r, "model_log_r": model_r,
    }])


#: Candidate inland decay lengths, km. The shipped 2.0 km gives an effective
#: decay of a few km against an observed 84 km, so the sweep reaches well past
#: it rather than bracketing it.
BASE_LENGTH_CANDIDATES = (
    2.0, 5.0, 10.0, 20.0, 30.0, 45.0, 60.0, 75.0, 90.0, 110.0, 130.0,
)

#: Candidate reference winds for the whitecap normalisation. Too low and the
#: ratio saturates at 1 on ordinary storm days, which flattens away exactly the
#: high-wind tail that delivers most of the annual salt; too high and the
#: source is uniformly tiny.
WHITECAP_REFERENCE_CANDIDATES = (10.0, 15.0, 20.0, 25.0)


def calibrate(ctx: object, cells: pd.DataFrame, year: int) -> pd.DataFrame:
    """Sweep transport and generation against the observed deposition field.

    Two parameters are swept and a third is solved. ``base_length_km`` sets the
    inland decay and ``whitecap_reference_mps`` sets where the source
    saturates; both change the SHAPE of the field, so each needs a run. The
    deposition maxima only scale it, so the best flux multiplier is solved in
    closed form per run as the ratio of medians - no search needed.

    Scored on shape, not on magnitude: magnitude is whatever the multiplier is
    set to, so letting it into the objective would reward a parameter set for
    being rescalable rather than for reproducing the gradient.
    """
    from hazard_platform.hazards.salt_spray.config import (
        SaltSprayHazardModelConfig,
    )

    rows = []
    print(f"\n{'=' * 78}")
    print("CALIBRATION against NADP wet chloride - sweeping shape, solving scale")
    print("=" * 78)
    print(f"  {'L0 km':>7}{'Wref m/s':>10}{'eff L km':>10}{'Spearman':>10}"
          f"{'flux x':>10}{'contrast':>10}")
    for base_length in BASE_LENGTH_CANDIDATES:
        for reference in WHITECAP_REFERENCE_CANDIDATES:
            config = SaltSprayHazardModelConfig()
            config.transport.base_length_km = base_length
            config.generation.whitecap_reference_mps = reference
            comparison = score(ctx, cells, year, config=config)
            frame = comparison.frame
            d = frame["distance_to_coast_km"].to_numpy(dtype=np.float64)
            model = frame["model_wet"].to_numpy(dtype=np.float64)
            observed = frame["observed_wet"].to_numpy(dtype=np.float64)
            length, _ = fit_decay_length_km(d, model)
            rho = spearman(model, observed)
            positive = model > 0
            multiplier = (
                float(np.median(observed[positive]) / np.median(model[positive]))
                if positive.any() else float("nan")
            )
            near = model[d <= 25.0]
            far = model[d >= 150.0]
            contrast = (
                float(np.median(near) / max(np.median(far), 1e-12))
                if len(near) and len(far) else float("nan")
            )
            rows.append({
                "base_length_km": base_length,
                "whitecap_reference_mps": reference,
                "effective_decay_km": length, "spearman": rho,
                "flux_multiplier": multiplier, "contrast": contrast,
            })
            print(f"  {base_length:>7.1f}{reference:>10.1f}{length:>10.1f}"
                  f"{rho:>+10.3f}{multiplier:>10.1f}{contrast:>10.1f}")

    scores = pd.DataFrame(rows)
    # The target is the OBSERVED shape: decay length 84.4 km and a coast-to-
    # inland contrast of 8.4x. Ranked on decay error, which is the thing the
    # shipped parameters get wrong by an order of magnitude.
    scores["decay_error"] = (scores["effective_decay_km"] - 84.4).abs()
    best = scores.sort_values(["decay_error"]).head(5)
    print("\n  closest to the observed 84.4 km decay:")
    for _, row in best.iterrows():
        print(f"    L0={row['base_length_km']:>5.1f} km  "
              f"Wref={row['whitecap_reference_mps']:>5.1f} m/s  ->  "
              f"eff L={row['effective_decay_km']:>6.1f} km  "
              f"rho={row['spearman']:+.3f}  "
              f"flux x{row['flux_multiplier']:.1f}  "
              f"contrast x{row['contrast']:.1f}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    scores.to_csv(OUTPUT / "calibration.csv", index=False)
    print(f"\n  written: {OUTPUT / 'calibration.csv'}")
    return scores


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, default=2019)
    parser.add_argument("--cells", type=int, default=180)
    parser.add_argument(
        "--calibrate", action="store_true",
        help="sweep transport and generation parameters against the observation",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for noisy in ("py4j", "pyspark", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    ctx, cells, year = prepare(args.year, args.cells)
    if args.calibrate:
        calibrate(ctx, cells, year)
        return
    comparison = score(ctx, cells, year)
    scores = report(comparison)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    comparison.frame.to_parquet(OUTPUT / "cells.parquet", index=False)
    scores.to_csv(OUTPUT / "scores.csv", index=False)
    print(f"\nwritten: {OUTPUT}")


if __name__ == "__main__":
    main()
