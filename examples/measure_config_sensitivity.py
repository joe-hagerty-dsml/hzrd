"""How much does a HAND-SET model constant actually matter?

Why this exists
---------------
``sensitivity/parameters.py`` sweeps ``_met``, ``_support`` and ``_chem``
specs - the model's INPUTS. Nothing in that module perturbs the model's
own CONFIG, so no hand-set constant in this repository has ever been shown
to matter or not to matter. That is the gap this closes.

It is not a substitute for estimation. Where a measurement exists the
repository calibrates against it - salt spray's ``max_dry_flux`` went from
60.0 to 4.73 against NADP TDep, corrosion's rate against ISO 9223 - and
where none exists a constant is set by judgement. The useful question in
that second case is not "what is the optimum" but "does the answer depend
on it at all", because:

* a constant the output is INSENSITIVE to can stay hand-set without
  apology, and fitting it would be fitting noise;
* a constant the output is SENSITIVE to is a measurement that needs
  acquiring, and naming which ones those are is the actionable result.

Method
------
One-at-a-time sweep over a declared range, holding everything else at its
default, with the pipeline re-run per point. Reported as the span of the
hazard index over the range and as an elasticity at the default. OAT is
deliberate and its limitation is stated: it cannot see interactions, so a
constant that reads inert here could still matter jointly. It answers the
cheaper question - "is this one obviously consequential" - on a fixture
small enough to run per point.

Usage::

    .venv/bin/python examples/measure_config_sensitivity.py [--hazard snow_shedding]
"""

from __future__ import annotations

import argparse
import datetime
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

logger = logging.getLogger("config_sensitivity")

N_DAYS = 180
START = datetime.date(2020, 1, 1)


@dataclass(frozen=True)
class ConfigParam:
    """One hand-set constant, its path in the config, and its range."""

    #: Dotted path from the model config root, e.g. "sleeve.dry_collection_floor".
    path: str
    lo: float
    hi: float
    units: str
    #: Why this range, and what the constant is for.
    note: str
    #: True when a measurement could in principle pin it down.
    measurable: bool = True


#: The constants added for the conductor sleeve and the snow/conductor bond.
#: Every one is literature-shaped and NONE is fitted to an observed release,
#: which is why they are the first set to be swept.
SLEEVE_PARAMS: tuple[ConfigParam, ...] = (
    ConfigParam("sleeve.dry_collection_floor", 0.0, 0.6, "fraction",
                "Collection efficiency floor for dry snow. 0.0 reproduces "
                "the defect where a -8 C storm loads nothing."),
    ConfigParam("sleeve.melt_kg_m2_per_degree_day", 0.5, 4.0, "kg/m2/K/day",
                "Degree-day ablation of the sleeve."),
    ConfigParam("sleeve.melt_threshold_c", -2.0, 2.0, "deg C",
                "Temperature above which the sleeve ablates."),
    ConfigParam("sleeve.max_load_kg_m2", 20.0, 60.0, "kg/m2",
                "Ceiling of the sleeve recursion; shares a value with "
                "intensity.load_saturation_kg_m2 by design."),
    ConfigParam("sleeve.present_load_kg_m2", 0.02, 1.0, "kg/m2",
                "Load above which the persistence counter runs."),
    ConfigParam("load_instability.bond_threshold_c", -6.0, 0.0, "deg C",
                "Below this the sleeve is frozen hard on and instability "
                "is zero. Sits on a fixture value at its default, which is "
                "a reason to check it."),
    ConfigParam("load_instability.bond_scale_c", 0.5, 6.0, "deg C",
                "Degrees from the threshold to a fully lubricated bond."),
    ConfigParam("load_instability.sinter_strength", 0.0, 1.0, "fraction",
                "How much a fortnight of sintering damps the weakness."),
    ConfigParam("load_instability.sinter_floor", 0.1, 1.0, "fraction",
                "Floor on the sintering damping; 1.0 disables sintering."),
)


def _get(obj: object, path: str) -> float:
    for part in path.split("."):
        obj = getattr(obj, part)
    return float(obj)


def _set(obj: object, path: str, value: float) -> None:
    parts = path.split(".")
    for part in parts[:-1]:
        obj = getattr(obj, part)
    setattr(obj, parts[-1], value)


def _fixture() -> tuple:
    """A loading storm then a thaw, the regime these constants act in."""
    import generate_all_hazards as G

    grid = G.build_h3_grid(2)
    met = G.synthesize_met(grid, N_DAYS)
    half = N_DAYS // 2
    out = []
    for cell in list(grid["h3_index_res9"]):
        part = met[met["h3_index_res9"] == cell].copy().reset_index(drop=True)
        part.loc[: half - 1, "temperature_mean_c"] = -6.0
        part.loc[: half - 1, "temperature_min_c"] = -10.0
        part.loc[: half - 1, "temperature_max_c"] = -2.0
        part.loc[: half - 1, "precipitation_mm"] = 8.0
        part.loc[half:, "temperature_mean_c"] = 3.0
        part.loc[half:, "temperature_min_c"] = 0.0
        part.loc[half:, "temperature_max_c"] = 6.0
        part.loc[half:, "precipitation_mm"] = 0.0
        out.append(part)
    return grid, pd.concat(out, ignore_index=True)


def _run_shedding(
    support_cfg: object,
    model_cfg: object,
    grid: pd.DataFrame,
    met: pd.DataFrame,
) -> float:
    """Mean snow-shedding index for one config pair."""
    import generate_all_hazards as G

    from hazard_platform.features.snow_shedding_support.shedding_support_builder import (
        SheddingSupportPipeline,
    )
    from hazard_platform.hazards.snow.pipeline import SnowHazardPipeline
    from hazard_platform.hazards.snow_shedding.shedding_pipeline import (
        SnowSheddingSupportPipeline,
    )

    domain = G.load_domain_config(G.DOMAIN_CONFIG)
    snow = SnowHazardPipeline().run(met, grid)
    pre = SheddingSupportPipeline(domain, support_cfg).run(
        grid, START, START + datetime.timedelta(days=N_DAYS - 1),
        wet_snow_hazard=snow, met=met,
    )
    gold = SnowSheddingSupportPipeline(model_cfg).run(
        pre, grid, source_forcing="historical",
    )
    return float(gold["snow_shedding_support_index"].mean())


def sweep(points: int = 5) -> pd.DataFrame:
    """One-at-a-time sweep of every sleeve and bond constant."""
    from hazard_platform.features.snow_shedding_support.config import (
        SheddingSupportConfig,
    )
    from hazard_platform.hazards.snow_shedding.config import (
        SnowSheddingModelConfig,
    )

    grid, met = _fixture()
    base = _run_shedding(
        SheddingSupportConfig(), SnowSheddingModelConfig(), grid, met,
    )
    logger.info("baseline index %.6f", base)

    rows = []
    for spec in SLEEVE_PARAMS:
        values = np.linspace(spec.lo, spec.hi, points)
        seen = []
        for value in values:
            support_cfg = SheddingSupportConfig()
            _set(support_cfg, spec.path, float(value))
            seen.append(_run_shedding(
                support_cfg, SnowSheddingModelConfig(), grid, met,
            ))
        seen = np.asarray(seen, dtype=float)
        default = _get(SheddingSupportConfig(), spec.path)
        span = float(seen.max() - seen.min())
        # Elasticity at the default: d(ln index) / d(ln param), by the
        # closest pair of swept points. Dimensionless, so constants in
        # different units are comparable.
        order = np.argsort(np.abs(values - default))[:2]
        i, j = sorted(order)
        elasticity = float("nan")
        if seen[i] > 0 and values[i] > 0 and values[j] != values[i]:
            d_ln_y = np.log(max(seen[j], 1e-12)) - np.log(max(seen[i], 1e-12))
            d_ln_x = np.log(max(values[j], 1e-12)) - np.log(max(values[i], 1e-12))
            if d_ln_x != 0:
                elasticity = d_ln_y / d_ln_x
        rows.append({
            "parameter": spec.path,
            "default": default,
            "lo": spec.lo, "hi": spec.hi, "units": spec.units,
            "index_lo": seen[0], "index_hi": seen[-1],
            "index_min": seen.min(), "index_max": seen.max(),
            "span": span,
            "span_frac_of_base": span / base if base else float("nan"),
            "elasticity": elasticity,
            "note": spec.note,
        })
        logger.info("%-44s span %.6f (%.1f%% of base)",
                    spec.path, span, 100.0 * span / base if base else 0.0)
    return pd.DataFrame(rows).sort_values("span", ascending=False)


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=int, default=5)
    parser.add_argument("--hazard", default="snow_shedding",
                        choices=("snow_shedding",),
                        help="only snow shedding's constants are declared yet")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        stream=sys.stdout)
    for noisy in ("hazard_platform", "real_support", "footprint_terrain"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    table = sweep(points=args.points)
    out = Path(__file__).parent / "demo_outputs" / "config_sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"{args.hazard}.csv", index=False)

    print(f"\n{'=' * 92}")
    print(f"hand-set constant sensitivity: {args.hazard}")
    print("=" * 92)
    print(f"  {'parameter':44}{'default':>10}{'span':>11}{'% of base':>11}"
          f"{'elasticity':>12}")
    for _, r in table.iterrows():
        print(f"  {r['parameter']:44}{r['default']:>10.3f}{r['span']:>11.6f}"
              f"{100 * r['span_frac_of_base']:>10.1f}%{r['elasticity']:>12.3f}")
    print(f"\nwritten: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
