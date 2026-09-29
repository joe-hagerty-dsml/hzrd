"""Fit the Drought composite's weights against observed drought onset.

The five weights in ``hazards/drought/config.py`` were hand-chosen. This fits
them to the US Drought Monitor instead, using the model's own functional form -
``sigmoid(scale * (sum_i w_i x_i - center))`` with the weights on the simplex -
so the result drops into the config without translation.

Run ``examples/validate_drought_usdm.py`` first: it writes the sample this reads,
including the five ``component_*`` columns the composite is built from.

How to read the output, and the two ways to fool yourself
--------------------------------------------------------
**Out-of-fold AUC is the number that matters, not the fit quality.** A weight set
fitted on all the data and then scored on that data will always look better than
it will behave. This prints both so the gap is visible.

**Weight stability decides whether to ship.** A weight that swings between folds
is fitted to those folds rather than to the physics, and no mean AUC redeems
that. The fitted drought weights move by under 0.09 across all folds, with
standard deviations of 0.005 to 0.025, which is why they were adopted.

Two things this deliberately does not fit. ``sigmoid_scale`` and
``sigmoid_center`` are a monotone transform of the weighted sum, so they cannot
change a ranking and a discrimination objective cannot learn them; they matter
only for calibrated probabilities, which this index cannot produce while four of
its five terms are normalized against the domain rather than a fixed
climatology. And the feature SET is left alone - a richer set of the model's
outputs reached 0.818 out-of-fold against 0.776 for the re-weighted five, so
changing which terms the composite uses has more headroom than re-weighting the
ones it has. That is a model change rather than a calibration, and is not
attempted here.

Usage::

    python examples/fit_drought_weights.py [--ridge 5e-4]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hazard_platform.hazards.drought.config import DroughtHazardModelConfig
from hazard_platform.validation import fitting as F
from hazard_platform.validation import metrics as M

SAMPLE = (
    Path(__file__).parent / "demo_outputs" / "drought_validation" / "sample.parquet"
)
OUTPUT = Path(__file__).parent / "demo_outputs" / "drought_validation"

#: The five normalized terms, in the order the config lists their weights.
COMPONENTS = (
    "component_cwd_medium_n",
    "component_spei_long_n",
    "component_dryness_persistence_n",
    "component_chronic_n",
    "component_shrink_swell_n",
)

#: component column -> config field, so the printed result is directly usable.
CONFIG_FIELD = {
    "component_cwd_medium_n": "w_cwd_medium",
    "component_spei_long_n": "w_spei_long",
    "component_dryness_persistence_n": "w_dryness_persistence",
    "component_chronic_n": "w_chronic",
    "component_shrink_swell_n": "w_shrink_swell",
}

GROUPS = ("year", "state")


def _per_fold_raw(frame: pd.DataFrame, column: str, group: str) -> np.ndarray:
    """AUC of a raw column within each held-out fold - the comparison baseline."""
    scores = [
        M.roc_auc(part["onset"], part[column])
        for _, part in frame.groupby(group)
        if part["onset"].sum() > 0
    ]
    return np.array([s for s in scores if np.isfinite(s)])


def main(argv: list[str] | None = None) -> int:
    """Fit the weights, report the out-of-fold gain, and print the config."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ridge", type=float, default=F.DEFAULT_RIDGE)
    args = parser.parse_args(argv)

    if not SAMPLE.exists():
        print(f"no sample at {SAMPLE}; run validate_drought_usdm.py first")
        return 1
    frame = pd.read_parquet(SAMPLE)
    missing = [c for c in COMPONENTS if c not in frame.columns]
    if missing:
        print(f"sample lacks the component columns {missing}; re-run the "
              "validation against a build that persists them")
        return 1

    shipped = DroughtHazardModelConfig().hazard_index
    print(f"sample: {len(frame):,} county-weeks, "
          f"{int(frame['onset'].sum())} onsets "
          f"(base rate {frame['onset'].mean():.2%})")
    print(f"ridge: {args.ridge:g}  (must stay small; a rare-event log loss is "
          f"tiny and a large ridge silently returns uniform weights)\n")

    report: dict[str, object] = {"ridge": args.ridge}
    for group in GROUPS:
        current = _per_fold_raw(frame, "drought_hazard_index", group)
        fitted = F.blocked_fit(frame, COMPONENTS, "onset", group, ridge=args.ridge)
        print(f"  by {group:6s} shipped {current.mean():.3f} "
              f"+-{current.std(ddof=1):.3f}   fitted {fitted.auc_mean:.3f} "
              f"+-{fitted.auc_std:.3f}   gain {fitted.auc_mean - current.mean():+.3f}"
              f"   ({fitted.folds_measurable} folds)")
        stability = F.weight_stability(fitted)
        report[f"out_of_fold_{group}"] = {
            "shipped_auc_mean": float(current.mean()),
            "fitted_auc_mean": fitted.auc_mean,
            "fitted_auc_std": fitted.auc_std,
            "folds": fitted.folds_measurable,
            "weight_spread_max": float(stability["spread"].max()),
        }

    print("\nweight stability across folds (the criterion for shipping):")
    stability = F.weight_stability(
        F.blocked_fit(frame, COMPONENTS, "onset", "state", ridge=args.ridge),
    )
    stability.index = [i.replace("component_", "").replace("_n", "")
                       for i in stability.index]
    print("  " + stability.round(3).to_string().replace("\n", "\n  "))

    full = F.fit_composite(frame, COMPONENTS, "onset", ridge=args.ridge)
    adopted = all(
        abs(getattr(shipped, CONFIG_FIELD[c]) - w) < 0.01
        for c, w in F.fit_composite(
            frame, COMPONENTS, "onset", ridge=args.ridge,
        ).as_config().items()
    )
    if adopted:
        print("\n  NOTE: the shipped weights ARE these fitted weights, so the")
        print("  gain above is near zero by construction and a refit that")
        print("  reproduces them is the expected, healthy result. The gain")
        print("  against the ORIGINAL hand-chosen weights was +0.023 by year")
        print("  and +0.032 by state; see hazards/drought/config.py.")

    print("\nfitted on all data - paste into hazards/drought/config.py:")
    for component, weight in full.as_config().items():
        was = getattr(shipped, CONFIG_FIELD[component])
        print(f"    {CONFIG_FIELD[component]:<26} = {weight:.3f}"
              f"    # was {was}")
    print(f"\n  (sigmoid_scale {shipped.sigmoid_scale} and sigmoid_center "
          f"{shipped.sigmoid_center} are NOT fitted - a monotone transform "
          f"cannot change a ranking)")

    report["fitted_weights"] = {
        CONFIG_FIELD[k]: round(v, 4) for k, v in full.as_config().items()
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "fitted_weights.json").write_text(json.dumps(report, indent=2))
    print(f"\nwritten: {OUTPUT / 'fitted_weights.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
