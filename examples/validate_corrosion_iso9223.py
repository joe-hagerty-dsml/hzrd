"""What can and cannot be validated about the exposed corrosion rate.

``corrosion_rate_um_yr`` is now an absolute quantity - ISO 9223:2012's
first-year rate for carbon steel, in micrometres per year - so unlike the
domain-relative index it is comparable against a measured mass loss, an ISO
corrosivity category, or an asset-life calculation.

It still cannot be validated against observations, and this script exists to
demonstrate why with numbers rather than assert it.

**The two dominant drivers are constants.** ISO 9223's dose-response is driven by
sulfur dioxide deposition and chloride deposition, with humidity and temperature
as modifiers. In this platform both deposition fields are hard-coded - 2.0 and
1.0 mg/m2/day of chloride, 0.5 and 0.3 of sulfur, the same value in every cell on
every day - which ``state_runner`` marks as "constant chemistry until the NADP
reader lands". So the exposed rate varies only through humidity and temperature,
and carries no marine gradient, no industrial gradient, and no urban gradient:
precisely the things that determine atmospheric corrosivity.

So this script reports two things:

1. **Conformance.** Does the implementation reproduce the standard? Checked
   against ISO 9223's own described environments and category bounds. This is
   verification against a document, not validation against nature, and it is the
   strongest claim available for a standards-based model.
2. **Reachable range.** How much of the real corrosivity span can the platform
   currently express, given its chemistry is pinned? That number is the size of
   the gap that ingesting measured deposition would close.

Usage::

    python examples/validate_corrosion_iso9223.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from hazard_platform.foundation.corrosivity import kernels as C

OUTPUT = Path(__file__).parent / "demo_outputs" / "corrosion_validation"

#: The platform's hard-coded chemistry, from examples/generate_all_hazards.py
#: and orchestration/state_runner.py. Weighted as the loading kernels weight
#: them, so these are what actually reach the dose-response.
PLATFORM_CHLORIDE_MG_M2_DAY = 0.35 * 2.0 + 0.30 * 1.0 + 0.10 * 3.0 + 0.25 * 5.0
PLATFORM_SULFUR_MG_M2_DAY = 0.60 * 0.5 + 0.40 * 0.3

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


def reachable_range() -> dict[str, float]:
    """How much of the corrosivity span survives the pinned chemistry."""
    rh_lo, rh_hi = HUMIDITY_SPAN
    t_lo, t_hi = TEMPERATURE_SPAN
    cl_lo, cl_hi = CHLORIDE_SPAN
    s_lo, s_hi = SULFUR_SPAN

    # What the platform can express: chemistry pinned, met free.
    grid = [
        _rate(PLATFORM_SULFUR_MG_M2_DAY, PLATFORM_CHLORIDE_MG_M2_DAY, rh, t)
        for rh in np.linspace(rh_lo, rh_hi, 25)
        for t in np.linspace(t_lo, t_hi, 25)
    ]
    platform_lo, platform_hi = float(min(grid)), float(max(grid))

    # What is physically reachable when chemistry varies too.
    full = [
        _rate(s_d, cl, rh, t)
        for s_d in np.linspace(s_lo, s_hi, 12)
        for cl in np.linspace(cl_lo, cl_hi, 12)
        for rh in np.linspace(rh_lo, rh_hi, 6)
        for t in np.linspace(t_lo, t_hi, 6)
    ]
    full_lo, full_hi = float(min(full)), float(max(full))

    return {
        "platform_min_um_yr": platform_lo,
        "platform_max_um_yr": platform_hi,
        "physical_min_um_yr": full_lo,
        "physical_max_um_yr": full_hi,
        "reachable_fraction_of_span": (platform_hi - platform_lo) / (full_hi - full_lo),
        "platform_categories": len({
            C.corrosivity_category(np.array([r]))[0] for r in grid
        }),
        "physical_categories": len({
            C.corrosivity_category(np.array([r]))[0] for r in full
        }),
    }


def main() -> int:
    """Report conformance and the reachable range."""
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

    span = reachable_range()
    print("\nReachable range given the platform's PINNED chemistry\n")
    print(f"  chloride reaching the dose-response: "
          f"{PLATFORM_CHLORIDE_MG_M2_DAY:.2f} mg/m2/day, constant everywhere")
    print(f"  sulfur reaching the dose-response:   "
          f"{PLATFORM_SULFUR_MG_M2_DAY:.2f} mg/m2/day, constant everywhere")
    n_cat = span["platform_categories"]
    plural = "y" if n_cat == 1 else "ies"
    print(f"  platform can express: {span['platform_min_um_yr']:7.2f} - "
          f"{span['platform_max_um_yr']:7.2f} um/yr "
          f"({n_cat} ISO categor{plural})")
    print(f"  physically reachable: {span['physical_min_um_yr']:7.2f} - "
          f"{span['physical_max_um_yr']:7.2f} um/yr "
          f"({span['physical_categories']} ISO categories)")
    print(f"  => the platform can express "
          f"{span['reachable_fraction_of_span']:.1%} of the corrosivity span")
    print("\n  Outcome validation is therefore blocked, not merely unattempted:")
    print("  the rate's two dominant drivers are constants, so there is no")
    print("  spatial signal to test against measured mass loss. Ingesting real")
    print("  deposition (NADP publishes measured wet deposition per site) is the")
    print("  prerequisite, and is what would make this rate worth validating.")

    table.to_csv(OUTPUT / "conformance.csv", index=False)
    (OUTPUT / "reachable_range.json").write_text(json.dumps(span, indent=2))
    print(f"\nwritten: {OUTPUT}")
    return 0 if agree else 1


if __name__ == "__main__":
    raise SystemExit(main())
