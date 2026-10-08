"""What can and cannot be validated about the exposed corrosion rate.

``corrosion_rate_um_yr`` is now an absolute quantity - ISO 9223:2012's
first-year rate for carbon steel, in micrometres per year - so unlike the
domain-relative index it is comparable against a measured mass loss, an ISO
corrosivity category, or an asset-life calculation.

When this script was first written the two dominant drivers were CONSTANTS -
chloride and sulfur deposition hard-coded at 2.55 and 0.42 mg/m2/day in every
cell on every day - and the exposed rate could express **3.5 % of the real
corrosivity span**, one ISO category, with no marine, industrial or urban
gradient. Measured NADP deposition is now wired in, and this script re-measures
that number.

It reports three things:

1. **Conformance.** Does the implementation reproduce the standard? Checked
   against ISO 9223's own described environments and category bounds. This is
   verification against a document, not validation against nature, and it is the
   strongest claim available for a standards-based model.
2. **Reachable range, then and now.** How much of the corrosivity span the
   platform can express with the old pinned chemistry against measured
   deposition sampled at every county centroid in the lower 48.

   The measured side is now NADP's **TDep total** deposition rather than NTN
   wet, because ISO 9223's dose-response is specified on wet plus dry and
   feeding it wet-only is a units error dressed as conservatism. Over 3,086
   counties that moves the expressible span from **8.12 % to 8.91 %** and the
   chloride range from 0.023-9.43 to 0.030-9.14 mg/m2/day. ``wet_only=True``
   reproduces the old figures so the two are compared rather than asserted.

   The gain is small, and the reason matters more than the number: county
   CENTROIDS sit inland of the shoreline where marine deposition peaks, so
   the sampled range stays far below ISO's classification range (chloride to
   500, sulfur to 90 mg/m2/day). Two of five categories remain reachable.
   Total deposition fixes the quantity, not the sampling geometry.
3. **The gradient NADP actually supplies**, coastal against interior - the
   spatial signal that was entirely absent before and that any future
   validation against measured mass loss would have to work through.

What this still does NOT do is validate against observed corrosion. Publicly
available measured mass-loss data (ISO CORRAG, ICP Materials) is not
machine-readable at scale, so the rate remains unvalidated against nature. What
changed is that it is now worth validating: before, there was no spatial signal
for an observation to disagree with.

And NADP measures **wet deposition only**, while ISO 9223's inputs are wet plus
dry. Dry deposition is the minority arm but not a negligible one - a measured
8.4 % of total chloride across CONUS, 20.0 % within 25 km of the coast, and
27.6 % for sulfur - so NTN wet-only values understate total
deposition most where corrosivity is highest - the categories below are a floor,
not an estimate.

Usage::

    python examples/validate_corrosion_iso9223.py
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from hazard_platform.foundation.corrosivity import kernels as C
from hazard_platform.sources import nadp, tdep

OUTPUT = Path(__file__).parent / "demo_outputs" / "corrosion_validation"

#: The chemistry this platform had BEFORE NADP: constants, weighted as the
#: loading kernels weight them, so these are what actually reached the
#: dose-response. Kept as the comparison point.
PINNED_CHLORIDE_MG_M2_DAY = 0.35 * 2.0 + 0.30 * 1.0 + 0.10 * 3.0 + 0.25 * 5.0
PINNED_SULFUR_MG_M2_DAY = 0.60 * 0.5 + 0.40 * 0.3

#: Annual NADP surface to sample. Matches state_runner.
NADP_YEAR = 2019

CACHE = Path(__file__).parent / "demo_outputs" / "cache" / "validation"

#: ISO 9223's described environment types, with deposition ranges from the
#: standard's own classification tables. The categories are what ISO assigns to
#: these environments, and are the conformance expectation.
ENVIRONMENTS = (
    ("rural inland", 5.0, 3.0, 70.0, 10.0, "C2"),
    ("urban", 25.0, 10.0, 75.0, 12.0, "C3"),
    ("industrial", 80.0, 5.0, 75.0, 12.0, "C4"),
    ("coastal marine", 10.0, 100.0, 80.0, 15.0, "C4"),
    ("severe marine", 15.0, 500.0, 82.0, 18.0, "C5"),
)

#: Realistic spans for the four drivers, for the reachable-range calculation.
CHLORIDE_SPAN = (1.0, 500.0)
SULFUR_SPAN = (1.0, 90.0)
HUMIDITY_SPAN = (55.0, 85.0)
TEMPERATURE_SPAN = (0.0, 25.0)


def _rate(p_d: float, s_d: float, rh: float, t: float) -> float:
    return float(C.first_year_rate_um_yr(
        np.array([p_d]), np.array([s_d]), np.array([rh]), np.array([t]),
    )[0])


def conformance() -> pd.DataFrame:
    """Does the implementation put ISO's environments in ISO's categories?"""
    rows = []
    for name, p_d, s_d, rh, t, expected in ENVIRONMENTS:
        rate = _rate(p_d, s_d, rh, t)
        got = C.corrosivity_category(np.array([rate]))[0]
        rows.append({
            "environment": name, "so2_mg_m2_day": p_d, "chloride_mg_m2_day": s_d,
            "humidity_pct": rh, "temperature_c": t,
            "rate_um_yr": round(rate, 2),
            "category": got, "iso_expects": expected, "agrees": got == expected,
        })
    return pd.DataFrame(rows)


def _county_deposition(*, wet_only: bool = False) -> pd.DataFrame:
    """Measured deposition at every county centroid in the lower 48.

    TOTAL deposition by default, from NADP's TDep surfaces, because ISO 9223's
    dose-response is specified on wet plus dry. ``wet_only=True`` reproduces
    the NTN-only figures this harness used to report, which is how the two are
    compared rather than asserted about.
    """
    gaz = pd.read_csv(CACHE / "gaz_counties_2023.csv", dtype={"fips": str})
    lats = gaz["lat"].to_numpy(dtype=float)
    lons = gaz["lon"].to_numpy(dtype=float)
    out = gaz[["fips", "state", "name", "lat", "lon"]].copy()
    if wet_only:
        chloride = nadp.fetch_deposition_grid(
            nadp.CHLORIDE, NADP_YEAR, cache_dir=CACHE / "nadp",
        )
        sulfate = nadp.fetch_deposition_grid(
            nadp.SULFATE, NADP_YEAR, cache_dir=CACHE / "nadp",
        )
        out["chloride_mg_m2_day"] = nadp.chloride_mg_m2_day(
            chloride.sample_points(lats, lons),
        )
        out["so2_mg_m2_day"] = nadp.sulfur_dioxide_mg_m2_day(
            sulfate.sample_points(lats, lons),
        )
    else:
        chloride = tdep.fetch_tdep_grid(
            tdep.CHLORIDE_TOTAL, NADP_YEAR, cache_dir=CACHE / "tdep",
        )
        sulfur = tdep.fetch_tdep_grid(
            tdep.SULFUR_TOTAL, NADP_YEAR, cache_dir=CACHE / "tdep",
        )
        # Verified positionally against NTN before use: a mis-projected grid
        # returns plausible numbers for the wrong counties.
        ntn = nadp.fetch_deposition_grid(
            nadp.CHLORIDE, NADP_YEAR, cache_dir=CACHE / "nadp",
        )
        wet = tdep.fetch_tdep_grid(
            tdep.CHLORIDE_WET, NADP_YEAR, cache_dir=CACHE / "tdep",
        )
        tdep.cross_check_against_ntn(wet, ntn, lats, lons)
        out["chloride_mg_m2_day"] = tdep.mg_m2_day(
            chloride.sample_points(lats, lons),
        )
        out["so2_mg_m2_day"] = tdep.sulfur_dioxide_mg_m2_day(
            sulfur.sample_points(lats, lons),
        )
    return out.dropna(subset=["chloride_mg_m2_day", "so2_mg_m2_day"])


def reachable_range(deposition: pd.DataFrame) -> dict[str, float]:
    """Corrosivity span expressible with pinned chemistry against measured.

    Humidity and temperature sweep their plausible ranges in both cases, so
    the only difference is whether deposition varies. That isolates what
    ingesting NADP actually bought.
    """
    rh_grid = np.linspace(*HUMIDITY_SPAN, 15)
    t_grid = np.linspace(*TEMPERATURE_SPAN, 15)

    def _span(
        chloride_values: Sequence[float], sulfur_values: Sequence[float],
    ) -> tuple[list[float], float, float]:
        rates = [
            _rate(s_d, cl, rh, t)
            for cl, s_d in zip(chloride_values, sulfur_values, strict=True)
            for rh in rh_grid
            for t in t_grid
        ]
        return rates, float(min(rates)), float(max(rates))

    pinned, pinned_lo, pinned_hi = _span(
        [PINNED_CHLORIDE_MG_M2_DAY], [PINNED_SULFUR_MG_M2_DAY],
    )
    # Sub-sample counties so the grid stays tractable; the extremes are what
    # matter and a few hundred counties already span them.
    step = max(1, len(deposition) // 300)
    sampled = deposition.iloc[::step]
    measured, measured_lo, measured_hi = _span(
        sampled["chloride_mg_m2_day"].tolist(),
        sampled["so2_mg_m2_day"].tolist(),
    )

    # The physical span, if deposition covered ISO's full classification.
    physical = [
        _rate(s_d, cl, rh, t)
        for s_d in np.linspace(*SULFUR_SPAN, 10)
        for cl in np.linspace(*CHLORIDE_SPAN, 10)
        for rh in np.linspace(*HUMIDITY_SPAN, 5)
        for t in np.linspace(*TEMPERATURE_SPAN, 5)
    ]
    phys_lo, phys_hi = float(min(physical)), float(max(physical))
    full = phys_hi - phys_lo

    def _cats(rates: Sequence[float]) -> int:
        return len({C.corrosivity_category(np.array([r]))[0] for r in rates})

    return {
        "pinned_min_um_yr": pinned_lo, "pinned_max_um_yr": pinned_hi,
        "pinned_fraction_of_span": (pinned_hi - pinned_lo) / full,
        "pinned_categories": _cats(pinned),
        "measured_min_um_yr": measured_lo, "measured_max_um_yr": measured_hi,
        "measured_fraction_of_span": (measured_hi - measured_lo) / full,
        "measured_categories": _cats(measured),
        "physical_min_um_yr": phys_lo, "physical_max_um_yr": phys_hi,
        "physical_categories": _cats(physical),
        "counties_sampled": float(len(sampled)),
        "counties_with_deposition": float(len(deposition)),
    }


def marine_gradient(deposition: pd.DataFrame) -> dict[str, float]:
    """The spatial signal NADP supplies that the constants could not.

    Coastal against interior chloride. This is the gradient that determines
    atmospheric corrosivity in practice, and with pinned chemistry it was
    exactly 1.0 by construction.
    """
    coastal = deposition[deposition["state"].isin(
        ("FL", "LA", "TX", "NC", "SC", "GA", "MS", "AL", "VA", "MD", "DE",
         "NJ", "NY", "CT", "RI", "MA", "NH", "ME", "CA", "OR", "WA"),
    )]
    interior = deposition[deposition["state"].isin(
        ("KS", "NE", "SD", "ND", "IA", "MO", "OK", "CO", "WY", "MT", "UT",
         "NV", "AZ", "NM", "ID", "MN", "WI", "IL", "IN", "OH", "KY", "TN",
         "AR", "WV", "PA", "MI", "VT"),
    )]
    return {
        "coastal_chloride_mean": float(coastal["chloride_mg_m2_day"].mean()),
        "interior_chloride_mean": float(interior["chloride_mg_m2_day"].mean()),
        "coastal_interior_ratio": float(
            coastal["chloride_mg_m2_day"].mean()
            / interior["chloride_mg_m2_day"].mean(),
        ),
        "chloride_p99_over_p01": float(
            deposition["chloride_mg_m2_day"].quantile(0.99)
            / max(deposition["chloride_mg_m2_day"].quantile(0.01), 1e-9),
        ),
        "so2_p99_over_p01": float(
            deposition["so2_mg_m2_day"].quantile(0.99)
            / max(deposition["so2_mg_m2_day"].quantile(0.01), 1e-9),
        ),
    }


def main() -> int:
    """Report conformance and the reachable range."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wet-only", action="store_true",
        help="use NTN wet deposition instead of TDep total, reproducing the "
             "figures this harness reported before total deposition existed",
    )
    args = parser.parse_args()
    wet_only = args.wet_only
    OUTPUT.mkdir(parents=True, exist_ok=True)

    table = conformance()
    print("ISO 9223 conformance - does the implementation match the standard?\n")
    print(f"  {'environment':16s} {'SO2':>6} {'Cl':>7} {'RH':>5} {'T':>5} "
          f"{'um/yr':>8}  {'got':>4} {'ISO':>4}  ok")
    for _, r in table.iterrows():
        print(f"  {r.environment:16s} {r.so2_mg_m2_day:6.1f} "
              f"{r.chloride_mg_m2_day:7.1f} {r.humidity_pct:5.1f} "
              f"{r.temperature_c:5.1f} {r.rate_um_yr:8.2f}  "
              f"{r.category:>4} {r.iso_expects:>4}  {'yes' if r.agrees else 'NO'}")
    agree = bool(table["agrees"].all())
    print(f"\n  all environments land in the category ISO describes: {agree}")

    deposition = _county_deposition(wet_only=args.wet_only)
    span = reachable_range(deposition)
    gradient = marine_gradient(deposition)

    print("\nReachable corrosivity span: PINNED chemistry vs MEASURED NADP\n")
    print(f"  counties with NADP coverage: "
          f"{span['counties_with_deposition']:.0f} "
          f"({span['counties_sampled']:.0f} sampled for the sweep)")
    print(f"  pinned    {span['pinned_min_um_yr']:7.2f} - "
          f"{span['pinned_max_um_yr']:7.2f} um/yr  "
          f"{span['pinned_categories']:.0f} categor"
          f"{'y' if span['pinned_categories'] == 1 else 'ies'}  "
          f"= {span['pinned_fraction_of_span']:5.1%} of the span")
    print(f"  measured  {span['measured_min_um_yr']:7.2f} - "
          f"{span['measured_max_um_yr']:7.2f} um/yr  "
          f"{span['measured_categories']:.0f} categories  "
          f"= {span['measured_fraction_of_span']:5.1%} of the span")
    print(f"  physical  {span['physical_min_um_yr']:7.2f} - "
          f"{span['physical_max_um_yr']:7.2f} um/yr  "
          f"{span['physical_categories']:.0f} categories")

    print("\nThe spatial gradient NADP supplies (was 1.00 by construction)\n")
    print(f"  coastal chloride mean  {gradient['coastal_chloride_mean']:7.3f} mg/m2/day")
    print(f"  interior chloride mean {gradient['interior_chloride_mean']:7.3f} mg/m2/day")
    print(f"  coastal / interior     {gradient['coastal_interior_ratio']:7.2f}x")
    print(f"  chloride p99 / p01     {gradient['chloride_p99_over_p01']:7.1f}x")
    print(f"  SO2      p99 / p01     {gradient['so2_p99_over_p01']:7.1f}x")

    print("\n  Still NOT validated against observed corrosion: public measured")
    print("  mass-loss data is not machine-readable at scale. What changed is")
    print("  that there is now a spatial signal for an observation to disagree")
    print("  with.")
    if wet_only:
        print("  These figures are from NTN WET deposition only, so they are a")
        print("  floor: wet-only omits the dry arm, a measured 8.4% of total")
        print("  chloride across CONUS and 20.0% within 25 km of the coast.")
    else:
        print("  The deposition is TDep TOTAL - the quantity ISO 9223")
        print("  specifies - so these are no longer a wet-only floor. TDep's")
        print("  dry arm is CMAQ bias-adjusted toward CASTNET, so it trades a")
        print("  weaker provenance for the right quantity. Pass --wet-only to")
        print("  reproduce the NTN figures.")

    (OUTPUT / "reachable_range.json").write_text(json.dumps(span, indent=2))
    (OUTPUT / "marine_gradient.json").write_text(json.dumps(gradient, indent=2))
    deposition.to_csv(OUTPUT / "county_deposition.csv", index=False)
    table.to_csv(OUTPUT / "conformance.csv", index=False)
    (OUTPUT / "reachable_range.json").write_text(json.dumps(span, indent=2))
    print(f"\nwritten: {OUTPUT}")
    return 0 if agree else 1


if __name__ == "__main__":
    raise SystemExit(main())
