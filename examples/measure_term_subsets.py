r"""Does any subset of each composite's terms beat the whole composite?

The wind hazard answered this for itself: all four non-pressure terms were
subtracting, and dropping them bought +0.15 AUC. That was not a wind-specific
accident - a composite is a weighted sum of min-max normalised terms, and any
term that correlates with the outcome more weakly than the others actively
dilutes the ranking. So the same question is worth asking of every composite
here, and this asks it.

The method, carried over from ``measure_wind_term_subsets.py``
---------------------------------------------------------------
A DROP experiment, not a refit. Inside every subset the SHIPPED relative
weights are kept, so nothing is fitted to the outcome -
``fit_composite_weights.py`` already refitted these and was rejected on all
four it tried. Dropping is a far weaker intervention and correspondingly
harder to overfit.

But CHOOSING which to drop is still selection, so the headline is an
out-of-fold number: the subset is picked on the training years and scored on
the held-out year, with the min-max bounds taken from the training years only
so the test fold's own range cannot leak into its features. A subset is only
recommended when the out-of-fold selection picks the SAME one in every fold.
A winner that changes per fold for a gain inside the fold spread is noise
being selected, which is how ``fit_composite_weights`` went wrong.

Two hazards need care
---------------------
**Thermal serves two outcomes with one index.** Heat and cold are scored
separately and deliberately - pooling them once hid an index that ranked
extreme cold as safer than mild weather. A subset that helps heat can
therefore wreck cold, and its freeze term exists FOR cold. So thermal is
judged on the MINIMUM of its two AUCs: a subset has to improve the worse
label, not the average, because one index has to serve both.

**Soil is scored on a proxy.** Its label is flood reports, which are evidence
that water arrived somewhere rather than that this cell's profile was
saturated. A win there is weaker evidence than the same number elsewhere.

Usage::

    python examples/measure_term_subsets.py [--min-gain 0.005]
"""

from __future__ import annotations

import argparse
import itertools
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from validate_hazards_storm_events import OUTPUT

from hazard_platform.validation import metrics as M

#: Minimum rank agreement between this harness's recomputed all-terms
#: blend and the hazard's own shipped index. Below it the harness is
#: analysing a different model and must say so instead of reporting.
FIDELITY_FLOOR = 0.99


@dataclass(frozen=True)
class Composite:
    """One hazard's index, its terms, and the labels it answers to."""

    key: str
    index_col: str
    #: ``(short name, gold column, config weight field)`` in weight order.
    #: The weight is READ FROM THE HAZARD'S CONFIG at run time, never
    #: copied here. The first version of this file hard-coded the numbers
    #: and wind immediately failed the fidelity gate at Spearman 0.440 -
    #: not because the harness was wrong about wind, but because wind's
    #: four non-pressure weights had been dropped to zero that same day
    #: and this table still held the retired five. A hand-kept copy of a
    #: fact that nothing compares, which is the defect this whole session
    #: has been chasing, reproduced here within the hour.
    terms: tuple[tuple[str, str, str], ...]
    #: ``hazard_platform.hazards.<module>.config.<class>`` to read from.
    config: tuple[str, str]
    #: Label tags this ONE index is scored against. More than one means the
    #: index has to serve both, and is judged on the worse of them.
    labels: tuple[str, ...]
    #: Raw columns in the sample that the index must beat.
    baselines: tuple[str, ...]
    note: str = ""


COMPOSITES: tuple[Composite, ...] = (
    Composite(
        "wind", "hazard_index",
        (
            ("pressure", "dynamic_pressure_pa", "a_pressure"),
            ("exceedance", "exceedance_count_7d", "b_exceedance"),
            ("variability", "variability_7d", "c_variability"),
            ("cumulative", "windowed_cumulative_7d", "d_cumulative"),
            ("fatigue", "fatigue_damage", "e_fatigue"),
        ),
        ("wind", "WindHazardModelConfig"),
        ("wind",), ("wind_speed_max", "gust_estimate"),
        note="already dropped to pressure alone; included as a control",
    ),
    Composite(
        "snow", "snow_hazard_index",
        (
            ("precip", "wet_snow_precipitation", "d1_precip"),
            ("sticking", "sticking_efficiency", "d2_sticking"),
            ("retention", "wetness_retention", "d3_retention"),
            ("cumulative", "cumulative_snow_exposure_7d", "d4_cumulative"),
            ("chronic", "chronic_snow_functional", "d5_chronic"),
            ("anomaly", "snow_anomaly", "d6_anomaly"),
        ),
        ("snow", "SnowHazardModelConfig"),
        ("snow",), ("precipitation", "cold_and_wet"),
    ),
    Composite(
        "soil", "hazard_index",
        (
            ("saturation", "saturation_ratio_adjusted", "a_saturation"),
            ("exceedance", "exceedance_count_7d", "b_exceedance"),
            ("anomaly", "anomaly_theta", "c_anomaly"),
            ("lateral", "cumulative_surplus_fc", "d_lateral"),
            ("persistence", "wet_day_count_7d", "e_persistence"),
        ),
        ("soil", "SoilHazardModelConfig"),
        ("soil",), ("precipitation",),
        note="label is a PROXY: flood reports, not measured soil moisture",
    ),
    Composite(
        "flood", "flood_hazard_index",
        (
            ("runoff", "total_runoff_mm", "w_runoff"),
            ("burst", "burst_intensity", "w_burst"),
            ("antecedent", "antecedent_wetness_index", "w_antecedent"),
            ("susceptibility", "inundation_susceptibility", "w_susceptibility"),
            ("ponding", "ponding_proxy_mm", "w_ponding"),
            ("groundwater", "shallow_groundwater_proxy", "w_groundwater"),
        ),
        ("flood", "FloodHazardModelConfig"),
        ("flood",), ("precipitation",),
    ),
    Composite(
        "thermal", "thermal_hazard_index",
        (
            ("tmean", "mean_temperature", "c1_tmean"),
            ("diurnal", "diurnal_temperature_range", "c2_diurnal"),
            ("solar", "solar_thermal_loading", "c3_solar"),
            ("hot", "hot_day_count_30d", "c4_hot"),
            ("freeze", "freeze_day_count_30d", "c5_freeze"),
            ("cumulative", "cumulative_thermal_exposure_30d", "c6_cumulative"),
            ("chronic", "chronic_thermal_functional", "c7_chronic"),
            ("anomaly", "temperature_anomaly", "c8_anomaly"),
        ),
        ("thermal", "ThermalHazardModelConfig"),
        ("thermal_heat", "thermal_cold"),
        ("temperature_max_c", "neg_temperature_min_c", "temperature_extremity"),
        note="ONE index, TWO outcomes: judged on the worse of them",
    ),
)


def shipped_weights(comp: Composite) -> dict[str, float]:
    """The hazard's CURRENT weights, read from its own config.

    Never a copy. ``wind`` proved why within an hour of this file being
    written: its four non-pressure weights had just been zeroed, and a
    hard-coded table here still held the retired five.
    """
    import importlib

    module_name, class_name = comp.config
    module = importlib.import_module(
        f"hazard_platform.hazards.{module_name}.config",
    )
    index = getattr(module, class_name)().hazard_index
    out = {}
    for name, _column, field in comp.terms:
        if not hasattr(index, field):
            raise RuntimeError(
                f"{comp.key}: config has no weight field {field!r}; it has "
                f"{sorted(index.model_dump())}. The term table in this file "
                "is out of step with the hazard's config."
            )
        out[name] = float(getattr(index, field))
    return out


def minmax(
    values: np.ndarray, bounds: tuple[float, float] | None = None,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Min-max to [0, 1]; ``bounds`` applies a fold's training range."""
    array = np.asarray(values, dtype=np.float64)
    if bounds is None:
        low, high = np.nanmin(array), np.nanmax(array)
    else:
        low, high = bounds
    span = high - low
    if not np.isfinite(span) or span < 1e-12:
        return np.zeros_like(array), (low, high)
    return (array - low) / span, (low, high)


def subsets(names: tuple[str, ...]) -> list[tuple[str, ...]]:
    """Every non-empty subset, smallest first."""
    out: list[tuple[str, ...]] = []
    for size in range(1, len(names) + 1):
        out.extend(itertools.combinations(names, size))
    return out


def blend(
    normed: dict[str, np.ndarray],
    subset: tuple[str, ...],
    weights: dict[str, float],
) -> np.ndarray:
    """Shipped weighted sum restricted to ``subset``.

    Unnormalised: AUC is scale-invariant, so only the relative weights
    inside the subset matter - and those are the shipped ones.
    """
    return sum(weights[name] * normed[name] for name in subset)


def worst_auc(
    sample: pd.DataFrame, score: np.ndarray, labels: tuple[str, ...],
) -> float:
    """The MINIMUM AUC across the labels one index has to serve.

    The mean would let a subset buy heat skill with cold skill, which is
    exactly the trade thermal was caught making once before.
    """
    return min(
        M.roc_auc(sample[f"event__{tag}"].to_numpy(), score) for tag in labels
    )


def measure(sample: pd.DataFrame, comp: Composite) -> pd.DataFrame:
    """Every subset of one composite, scored on its own footprint."""
    columns = {n: f"{comp.key}__{c}" for n, c, _ in comp.terms}
    weights = shipped_weights(comp)
    names = tuple(n for n, _, _ in comp.terms if weights[n] > 0.0)
    if not names:
        raise RuntimeError(f"{comp.key}: every shipped weight is zero")
    rows = []
    normed = {
        n: minmax(sample[c].to_numpy(dtype=float))[0] for n, c in columns.items()
    }
    measure.last_normed = normed
    measure.last_weights = weights
    measure.last_names = names
    for subset in subsets(names):
        score = blend(normed, subset, weights)
        rows.append({
            "hazard": comp.key, "n_terms": len(subset),
            "subset": "+".join(subset),
            "auc_worst_label": worst_auc(sample, score, comp.labels),
            **{
                f"auc_{tag}": M.roc_auc(
                    sample[f"event__{tag}"].to_numpy(), score,
                )
                for tag in comp.labels
            },
        })
    return pd.DataFrame(rows).sort_values("auc_worst_label", ascending=False)


def out_of_fold(sample: pd.DataFrame, comp: Composite) -> dict:
    """Pick the subset on training years, score it on the held-out year."""
    columns = {n: f"{comp.key}__{c}" for n, c, _ in comp.terms}
    weights = shipped_weights(comp)
    names = tuple(n for n, _, _ in comp.terms if weights[n] > 0.0)
    years = sorted(sample["year"].unique())
    folds = []
    for held in years:
        train = (sample["year"] != held).to_numpy()
        test = ~train
        if any(sample[f"event__{t}"].to_numpy()[test].sum() == 0
               for t in comp.labels):
            continue
        tr, te = {}, {}
        for name, col in columns.items():
            values = sample[col].to_numpy(dtype=float)
            scaled, bounds = minmax(values[train])
            tr[name] = scaled
            te[name], _ = minmax(values[test], bounds=bounds)
        train_rows, test_rows = sample[train], sample[test]
        best, best_auc = None, -np.inf
        for subset in subsets(names):
            auc = worst_auc(train_rows, blend(tr, subset, weights), comp.labels)
            if np.isfinite(auc) and auc > best_auc:
                best, best_auc = subset, auc
        folds.append({
            "held": held, "subset": "+".join(best),
            "held_auc": worst_auc(
                test_rows, blend(te, best, weights), comp.labels,
            ),
        })
    chosen = {f["subset"] for f in folds}
    return {
        "folds": folds,
        "stable": len(chosen) == 1,
        "subset": folds[0]["subset"] if len(chosen) == 1 else None,
        "mean_held_auc": float(np.nanmean([f["held_auc"] for f in folds])),
    }


def main(argv: list[str] | None = None) -> int:
    """Measure every composite and report what survives selection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--min-gain", type=float, default=0.005,
        help="Minimum out-of-fold gain over the shipped index to recommend",
    )
    args = parser.parse_args(argv)

    sample = pd.read_parquet(OUTPUT / "sample.parquet")
    print(f"footprint: {len(sample):,} county-days, "
          f"{sample['fips'].nunique()} counties, "
          f"{sample['year'].nunique()} years\n")

    tables, verdicts = [], []
    for comp in COMPOSITES:
        missing = [
            f"{comp.key}__{c}" for _, c, _ in comp.terms
            if f"{comp.key}__{c}" not in sample.columns
        ]
        if missing:
            print(f"{comp.key}: sample lacks {missing}; SKIPPED\n")
            continue
        rows = sample.dropna(
            subset=[f"{comp.key}__{c}" for _, c, _ in comp.terms]
            + [f"{comp.key}__{comp.index_col}"]
            + [b for b in comp.baselines if b in sample.columns],
        )
        table = measure(rows, comp)
        tables.append(table)
        normed_all = measure.last_normed
        weights_all = measure.last_weights
        names_all = measure.last_names

        shipped_score = rows[f"{comp.key}__{comp.index_col}"].to_numpy(float)
        shipped = worst_auc(rows, shipped_score, comp.labels)
        # The LIVE terms, not every declared term: a weight already at
        # zero is not a candidate to drop, and joining all of them produced
        # a subset name that the table (built from live terms only) does
        # not contain.
        live_weights = shipped_weights(comp)
        all_terms = "+".join(
            n for n, _, _ in comp.terms if live_weights[n] > 0.0
        )
        best_raw, best_raw_auc = None, -np.inf
        for name in comp.baselines:
            if name not in rows.columns:
                continue
            auc = worst_auc(rows, rows[name].to_numpy(float), comp.labels)
            if auc > best_raw_auc:
                best_raw, best_raw_auc = name, auc

        print(f"{'=' * 74}\n{comp.key.upper()}  ({len(rows):,} rows"
              f"{'; ' + comp.note if comp.note else ''})")
        if len(comp.labels) > 1:
            print(f"  judged on the WORSE of {comp.labels}")
        print(f"  {'subset':46s} {'worst':>7s} "
              + " ".join(f"{t[:11]:>11s}" for t in comp.labels))
        for _, row in table.head(5).iterrows():
            print(f"  {row['subset']:46s} {row['auc_worst_label']:7.4f} "
                  + " ".join(f"{row[f'auc_{t}']:11.4f}" for t in comp.labels))
        all_recomputed = float(
            table.loc[table["subset"] == all_terms, "auc_worst_label"].iloc[0]
        )
        print(f"  {'(all terms, recomputed - THE BASELINE)':46s} "
              f"{all_recomputed:7.4f}")
        print(f"  {'shipped index column':46s} {shipped:7.4f}")

        # FIDELITY GATE. Recomputing all terms with the shipped weights must
        # reproduce the shipped index's ORDERING. If it does not, this
        # harness is not blending the model it claims to be analysing, and
        # no subset conclusion drawn from it is valid.
        #
        # This exists because thermal failed it at 0.140 against the
        # column's 0.847 - strongly ANTI-correlated. Its pipeline enters
        # temperature as magnitudes about the degree-day balance point
        # rather than as a min-max of the raw gold column, so a naive
        # renormalisation reproduces nothing. The only reason that was
        # caught is that 0.140 is absurd on its face; the same error
        # landing at 0.78 would have been shipped as a finding. Hence a
        # gate rather than a reading.
        from scipy.stats import spearmanr

        recomputed_series = blend(normed_all, tuple(names_all), weights_all)
        usable = np.isfinite(recomputed_series) & np.isfinite(shipped_score)
        fidelity = float(
            spearmanr(recomputed_series[usable], shipped_score[usable]).statistic
        ) if usable.sum() > 10 else float("nan")
        faithful = np.isfinite(fidelity) and fidelity >= FIDELITY_FLOOR
        print(f"  {'fidelity vs shipped index (Spearman)':46s} "
              f"{fidelity:7.4f}  {'OK' if faithful else 'FAILS'}")
        if not faithful:
            print(f"  => CANNOT JUDGE: this harness does not reproduce "
                  f"{comp.key}'s own index (Spearman {fidelity:.3f} < "
                  f"{FIDELITY_FLOOR}), so its terms do not blend the way "
                  "assumed here. Any subset verdict would be about a "
                  "different model. Needs the pipeline's own term "
                  "transforms, not a renormalisation of its gold columns.")
            print()
            verdicts.append({
                "hazard": comp.key, "shipped": shipped,
                "all_terms_recomputed": all_recomputed,
                "fidelity": fidelity, "faithful": False,
                "oof_subset": None, "oof_auc": float("nan"),
                "stable": False, "gain": float("nan"),
                "best_raw": best_raw, "best_raw_auc": best_raw_auc,
                "recommend_drop": False,
            })
            continue

        oof = out_of_fold(rows, comp)
        print(f"  out-of-fold: {'STABLE' if oof['stable'] else 'UNSTABLE'}, "
              f"mean held-out {oof['mean_held_auc']:.4f}")
        for fold in oof["folds"]:
            print(f"      {fold['held']} held out: chose "
                  f"{fold['subset']} -> {fold['held_auc']:.4f}")
        # The gain is measured against the ALL-TERMS subset recomputed in
        # this harness, NOT against the shipped index column. They are not
        # the same number: the pipeline min-max normalises each term over
        # its whole run including burn-in, while this renormalises over the
        # scored rows, and for snow that is worth 0.044 of AUC (0.837
        # recomputed against the column's 0.793). Comparing a subset here
        # to the shipped column would charge the drop for a normalisation
        # difference, in whichever direction happened to flatter it.
        # The shipped column is still printed, for reference.
        recomputed_all = float(
            table.loc[table["subset"] == all_terms, "auc_worst_label"].iloc[0]
        )
        gain = oof["mean_held_auc"] - recomputed_all
        recommend = (
            oof["stable"]
            and oof["subset"] != all_terms
            and gain >= args.min_gain
        )
        print(f"  best raw rival: {best_raw} {best_raw_auc:.4f}")
        if recommend:
            against = (
                f"Still loses to {best_raw}"
                if oof["mean_held_auc"] < best_raw_auc
                else "BEATS every raw rival"
            )
            print(f"  => DROP to [{oof['subset']}]: {gain:+.4f} vs all "
                  f"terms. {against}")
        elif not oof["stable"]:
            print("  => KEEP: the out-of-fold winner changes per fold, so a "
                  "drop would be selecting noise")
        elif oof["subset"] == all_terms:
            print("  => KEEP: every term earns its place out-of-fold")
        else:
            print(f"  => KEEP: {gain:+.4f} is below the {args.min_gain} floor")
        print()
        verdicts.append({
            "hazard": comp.key, "shipped": shipped,
            "all_terms_recomputed": recomputed_all,
            "fidelity": fidelity, "faithful": True,
            "oof_subset": oof["subset"], "oof_auc": oof["mean_held_auc"],
            "stable": oof["stable"], "gain": gain,
            "best_raw": best_raw, "best_raw_auc": best_raw_auc,
            "recommend_drop": recommend,
        })

    frame = pd.DataFrame(verdicts)
    destination = OUTPUT / "term_subsets_all.csv"
    pd.concat(tables, ignore_index=True).to_csv(destination, index=False)
    frame.to_csv(OUTPUT / "term_subsets_verdicts.csv", index=False)
    print(f"{'=' * 74}\nSUMMARY")
    print(frame[["hazard", "fidelity", "faithful", "all_terms_recomputed",
                 "oof_auc", "gain", "stable", "recommend_drop",
                 "best_raw_auc"]].to_string(index=False))
    print(f"\nwrote {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
