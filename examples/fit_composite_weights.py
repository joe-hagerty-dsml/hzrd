"""Refit the Storm-Events composites, against the bar they actually failed.

Four of the platform's composites do not beat one of their own inputs when
scored against NOAA Storm Events:

======  =====================  =============================================
hazard  shipped index (AUC)    beaten by
======  =====================  =============================================
wind    0.822                  ``wind_speed_max`` 0.931
snow    0.707                  a two-line ``cold_and_wet`` 0.916
soil    0.719                  raw ``precipitation`` 0.895
flood   0.885                  raw ``precipitation`` 0.895
======  =====================  =============================================

That is the finding this harness exists to act on. ``fit_drought_weights.py``
did the same job for drought and moved it 0.770 -> 0.802, but drought was
already beating its own best single input; these are not.

The bar is the best single input, not the shipped index
-------------------------------------------------------
Scoring a refit against the SHIPPED composite is the comfortable comparison
and the wrong one. A refit will nearly always beat the hand-chosen weights -
that is what fitting does - and reporting that gain says nothing about whether
the composite earns its complexity. So the baseline here is

    max(shipped index, every declared baseline, every single component)

measured per fold on the same folds. A composite that cannot beat its own best
ingredient should be replaced by that ingredient, and saying so is the useful
output. This is the lesson ice already taught: see
``ice_corrosion_validation`` - a 2-line ``cold_and_wet`` predictor beat the
whole ice composite at 0.934, and the right response was to report it, not to
refit until the composite won.

What decides shipping
---------------------
**Weight stability**, as in the drought fit. A weight that swings between folds
is fitted to the folds rather than to the physics, and no mean AUC redeems it.
``--max-spread`` is the gate.

Read the weight table twice
---------------------------
At the default ridge the fitted weights come out close to uniform, and that is
**not** evidence that a composite's terms are equally informative - a
rare-event log loss is tiny, so the penalty dominates it. Measured on flood,
dropping the ridge from 5e-4 to 0 moves the weights from a near-uniform
0.10-0.26 to runoff **0.508**, burst **0.369**, susceptibility 0.032 and
ponding **exactly 0** - while the across-fold spread blows up from 0.061 to
0.424. So the differentiated answer is the honest one about what the data say,
and it is also unstable enough to be fitted to the folds rather than the
physics. Both tables are printed for that reason. The verdict is unchanged
across three orders of magnitude of ridge, which is what makes the null
robust rather than an artefact of regularisation.

Three deliberate non-goals. ``sigmoid_scale`` and ``sigmoid_center`` are a
monotone transform of the weighted sum, so a discrimination objective cannot
learn them. The feature SET is left alone - changing which terms a composite
uses is a model change, not a calibration. And the ridge stays small: a
rare-event log loss is tiny, and a ridge scaled for a balanced problem
silently returns uniform weights, which then look like a stable fit.

Usage::

    python examples/fit_composite_weights.py [--hazards wind,snow,soil,flood]
                                             [--ridge 5e-4] [--max-spread 0.09]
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

from validate_hazards_storm_events import (
    FLOOD_TERMS,
    SNOW_TERMS,
    SOIL_TERMS,
    WIND_TERMS,
)

from hazard_platform.validation import fitting as F
from hazard_platform.validation import metrics as M

SAMPLE = (
    Path(__file__).parent / "demo_outputs" / "storm_events_validation"
    / "sample.parquet"
)
OUTPUT = Path(__file__).parent / "demo_outputs" / "storm_events_validation"

logger = logging.getLogger(__name__)

GROUPS = ("year", "state")

#: A second, effectively unregularised fit is reported alongside the default.
#: Not zero: ``fit_composite`` can divide by a zero-curvature direction when a
#: term carries no information at all, and a tiny ridge keeps that finite
#: without materially penalising anything.
UNREGULARISED = 1e-9


class Composite:
    """One hazard's composite: its terms, its label, and its config fields."""

    def __init__(
        self,
        key: str,
        index_column: str,
        terms: tuple[str, ...],
        config_fields: tuple[str, ...],
        baselines: tuple[str, ...],
        event_types: tuple[str, ...],
        months: tuple[int, ...] | None = None,
    ) -> None:
        self.key = key
        self.index_column = index_column
        self.terms = terms
        self.config_fields = config_fields
        self.baselines = baselines
        self.event_types = event_types
        self.months = months

    @property
    def term_columns(self) -> list[str]:
        """Sample column names for the terms - prefixed by hazard key."""
        return [f"{self.key}__{term}" for term in self.terms]


#: ``config_fields`` is positional against ``terms``, so a printed result
#: drops into the config. A mismatched order here would silently assign the
#: runoff weight to the burst term and still produce a plausible config - and
#: the names are NOT uniform across hazards (wind uses ``a_``/``b_``, snow
#: ``d1_``/``d2_``, flood ``w_``), so they are read off the configs rather
#: than guessed. ``test_the_config_fields_exist_on_the_shipped_config``
#: caught three of these four lists invented wrong on the first attempt.
COMPOSITES = (
    Composite(
        key="wind", index_column="wind__hazard_index", terms=WIND_TERMS,
        config_fields=("a_pressure", "b_exceedance", "c_variability",
                       "d_cumulative", "e_fatigue"),
        baselines=("wind_speed_max", "gust_estimate"),
        event_types=("High Wind", "Strong Wind"),
    ),
    Composite(
        key="snow", index_column="snow__snow_hazard_index", terms=SNOW_TERMS,
        config_fields=("d1_precip", "d2_sticking", "d3_retention",
                       "d4_cumulative", "d5_chronic", "d6_anomaly"),
        baselines=("precipitation", "cold_and_wet"),
        event_types=("Heavy Snow", "Winter Storm", "Blizzard",
                     "Lake-Effect Snow"),
        months=(11, 12, 1, 2, 3),
    ),
    Composite(
        key="soil", index_column="soil__hazard_index", terms=SOIL_TERMS,
        config_fields=("a_saturation", "b_exceedance", "c_anomaly",
                       "d_lateral", "e_persistence"),
        baselines=("precipitation",),
        event_types=("Flood", "Flash Flood"),
    ),
    Composite(
        key="flood", index_column="flood__flood_hazard_index",
        terms=FLOOD_TERMS,
        config_fields=("w_runoff", "w_burst", "w_antecedent",
                       "w_susceptibility", "w_ponding", "w_groundwater"),
        baselines=("precipitation", "liquid_precipitation_mm"),
        event_types=("Flood", "Flash Flood"),
    ),
)


def normalise_terms(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Min-max each term to ``[0, 1]``, as the pipelines do before weighting.

    One difference worth naming: a pipeline normalises over its own run
    domain, while this normalises over the validation sample. The weights are
    therefore fitted on a slightly different scaling than they will be applied
    under - a consequence of the index being domain-relative, not of this
    harness. It affects magnitudes, not ranks within a fold.
    """
    out = frame.copy()
    for column in columns:
        values = out[column].to_numpy(dtype=np.float64)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            out[column] = 0.0
            continue
        low, high = float(finite.min()), float(finite.max())
        span = high - low
        if span <= 0:
            # A constant term carries no information. 0.5 rather than 0 or a
            # min-max of 0/0, which would amplify round-off into a full range.
            out[column] = 0.5
            continue
        out[column] = np.clip(
            (np.nan_to_num(values, nan=low) - low) / span, 0.0, 1.0,
        )
    return out


def per_fold_auc(
    frame: pd.DataFrame, column: str, label: str, group: str,
) -> np.ndarray:
    """AUC of one raw column within each fold - how a baseline is scored."""
    scores = []
    for _, part in frame.groupby(group):
        if part[label].sum() == 0 or part[label].sum() == len(part):
            continue
        value = M.roc_auc(part[label], part[column])
        if np.isfinite(value):
            scores.append(value)
    return np.array(scores)


def best_single_input(
    frame: pd.DataFrame, composite: Composite, label: str, group: str,
) -> tuple[str, float]:
    """The strongest single predictor available, and its per-fold mean AUC.

    Includes the shipped index, every declared baseline AND every individual
    component. A composite has to beat all of them to be worth having.
    """
    candidates = [composite.index_column, *composite.baselines,
                  *composite.term_columns]
    best_name, best_auc = "", -np.inf
    for name in candidates:
        if name not in frame.columns:
            continue
        scores = per_fold_auc(frame, name, label, group)
        if scores.size == 0:
            continue
        # A predictor anti-correlated with the label carries the same
        # information with a sign flip, so it is scored on its magnitude -
        # otherwise thermal's cold defect would have read as "no signal"
        # rather than as "strongly inverted".
        mean = float(scores.mean())
        oriented = max(mean, 1.0 - mean)
        if oriented > best_auc:
            best_name, best_auc = name, oriented
            if oriented > mean:
                best_name = f"{name} (inverted)"
    return best_name, best_auc


def build_label(
    frame: pd.DataFrame, composite: Composite, events: pd.DataFrame,
) -> pd.DataFrame:
    """Restrict to the composite's months and attach its event label."""
    out = frame
    if composite.months:
        out = out[out["month"].isin(composite.months)]
    return out.copy()


def assert_sample_matches_config(frame: pd.DataFrame) -> None:
    """Refuse to fit a sample that is not the one ``config.json`` describes.

    ``sample.parquet`` is gitignored and regenerable, while ``scores.csv`` and
    ``config.json`` are tracked - so a smaller re-run (``--counties-per-state
    2`` while testing something) silently leaves a local sample that disagrees
    with the committed scores. Fitting on it produces real-looking weights
    from a fraction of the data and says nothing about it.

    This has already happened once: a determinism check overwrote the
    95-county sample with a 20-county one, and only the tracked files could be
    restored from git.
    """
    config_path = OUTPUT / "config.json"
    if not config_path.exists():
        logger.warning(
            "no config.json beside the sample; cannot verify it is the run "
            "the committed scores describe",
        )
        return
    expected = json.loads(config_path.read_text()).get("counties")
    if expected is None:
        return
    found = int(frame["fips"].nunique())
    # config.json records the counties SELECTED; a few yield no gridMET land
    # cells and are skipped, so a small shortfall is expected and a large one
    # is a different run.
    if found < expected - 5:
        raise SystemExit(
            f"sample.parquet holds {found} counties but config.json describes "
            f"{expected}. This is a smaller run than the committed scores "
            f"came from - re-run validate_hazards_storm_events.py with the "
            f"full roster before fitting."
        )


def main(argv: list[str] | None = None) -> int:
    """Refit each composite and report whether it beats its best ingredient."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hazards", default="wind,snow,soil,flood")
    parser.add_argument("--ridge", type=float, default=F.DEFAULT_RIDGE)
    parser.add_argument(
        "--max-spread", type=float, default=0.09,
        help="largest across-fold weight spread that still ships",
    )
    args = parser.parse_args(argv)

    if not SAMPLE.exists():
        print(f"no sample at {SAMPLE}; run "
              "validate_hazards_storm_events.py first")
        return 1
    frame = pd.read_parquet(SAMPLE)
    assert_sample_matches_config(frame)
    wanted = {h.strip() for h in args.hazards.split(",") if h.strip()}
    report: dict[str, object] = {"ridge": args.ridge,
                                 "max_spread": args.max_spread}

    print(f"sample: {len(frame):,} county-days, {frame['fips'].nunique()} "
          f"counties, {frame['year'].min()}-{frame['year'].max()}")
    print(f"ridge {args.ridge:g}, spread gate {args.max_spread}\n")

    for composite in COMPOSITES:
        if composite.key not in wanted:
            continue
        # The sample's label column is named for the target TAG, which is
        # the score_key where one exists (thermal splits into heat and cold)
        # and the hazard key otherwise.
        label = f"event__{composite.key}"
        if label not in frame.columns:
            print(f"{composite.key}: sample carries no '{label}' column; "
                  "re-run the validation against a build that persists the "
                  "per-target labels")
            continue
        missing = [c for c in composite.term_columns
                   if c not in frame.columns]
        if missing:
            print(f"{composite.key}: sample lacks {missing}; re-run "
                  "validate_hazards_storm_events.py now that the target "
                  "declares its components")
            continue

        subset = build_label(frame, composite, frame)
        subset = normalise_terms(subset, composite.term_columns)
        events = int(subset[label].sum())
        print(f"{'=' * 70}\n{composite.key}: {events} events over "
              f"{len(subset):,} county-days "
              f"(base rate {subset[label].mean():.3%})")
        if events < 30:
            print("  too few events to fit; reported, not fitted")
            continue

        entry: dict[str, object] = {"events": events, "rows": len(subset)}
        for group in GROUPS:
            shipped = per_fold_auc(
                subset, composite.index_column, label, group,
            )
            rival, rival_auc = best_single_input(
                subset, composite, label, group,
            )
            fitted = F.blocked_fit(
                subset, composite.term_columns, label, group,
                ridge=args.ridge,
            )
            spread = float(F.weight_stability(fitted)["spread"].max())
            beats = fitted.auc_mean - rival_auc
            print(f"  by {group:5s}  shipped {shipped.mean():.3f}   "
                  f"refit {fitted.auc_mean:.3f} +-{fitted.auc_std:.3f}   "
                  f"best single {rival_auc:.3f} ({rival})")
            print(f"  {'':9s} refit - best single = {beats:+.3f}   "
                  f"weight spread {spread:.3f}   "
                  f"{fitted.folds_measurable} folds")
            entry[group] = {
                "shipped_auc": float(shipped.mean()) if shipped.size else None,
                "refit_auc": fitted.auc_mean,
                "refit_auc_std": fitted.auc_std,
                "best_single": rival,
                "best_single_auc": rival_auc,
                "refit_minus_best_single": beats,
                "weight_spread_max": spread,
                "folds": fitted.folds_measurable,
            }

        stability = F.weight_stability(
            F.blocked_fit(
                subset, composite.term_columns, label, "state",
                ridge=args.ridge,
            ),
        )
        stability.index = composite.config_fields
        print("\n  weight stability across state folds:")
        print("    " + stability.round(3).to_string().replace("\n", "\n    "))

        # The same table at a near-zero ridge, because the regularised one is
        # easy to misread. At the default ridge these weights come out close
        # to uniform, and uniform does NOT mean "the terms are equally
        # informative" - it means the penalty dominated a rare-event log loss
        # that is tiny. Unregularised, flood's weights go to runoff 0.51 and
        # burst 0.37 with ponding at exactly 0, and the spreads blow up from
        # 0.06 to 0.42: differentiated and unstable. Printing both stops a
        # reader taking either one at face value.
        bare = F.weight_stability(
            F.blocked_fit(
                subset, composite.term_columns, label, "state",
                ridge=UNREGULARISED,
            ),
        )
        bare.index = composite.config_fields
        print(f"\n  the same, at ridge {UNREGULARISED:g} - what the data alone "
              f"says, and how unstable it is:")
        print("    " + bare.round(3).to_string().replace("\n", "\n    "))
        entry["unregularised_weight_mean"] = {
            field: round(float(value), 4)
            for field, value in bare["mean"].items()
        }
        entry["unregularised_spread_max"] = float(bare["spread"].max())

        full = F.fit_composite(
            subset, composite.term_columns, label, ridge=args.ridge,
        )
        weights = dict(
            zip(composite.config_fields, full.as_config().values(),
                strict=True),
        )
        entry["fitted_weights"] = {k: round(v, 4) for k, v in weights.items()}

        by_state = entry["state"]
        verdict = (
            "SHIP" if (
                by_state["refit_minus_best_single"] > 0
                and by_state["weight_spread_max"] <= args.max_spread
            ) else "DO NOT SHIP"
        )
        entry["verdict"] = verdict
        print(f"\n  verdict: {verdict}")
        if verdict != "SHIP":
            reasons = []
            if by_state["refit_minus_best_single"] <= 0:
                reasons.append(
                    f"the refit still loses to {by_state['best_single']} by "
                    f"{-by_state['refit_minus_best_single']:.3f}"
                )
            if by_state["weight_spread_max"] > args.max_spread:
                reasons.append(
                    f"weights move {by_state['weight_spread_max']:.3f} across "
                    f"folds, over the {args.max_spread} gate"
                )
            print("    because " + "; and ".join(reasons))
        else:
            print("    fitted weights, for the config:")
            for field, weight in weights.items():
                print(f"      {field:<22} = {weight:.3f}")
        report[composite.key] = entry
        print()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "fitted_composite_weights.json"
    path.write_text(json.dumps(report, indent=2, default=float))
    print(f"written: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
