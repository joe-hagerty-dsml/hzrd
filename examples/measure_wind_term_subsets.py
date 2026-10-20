r"""Does ANY subset of the wind composite's five terms beat one term alone?

The three-arm ASOS validation found that removing any single non-pressure
term IMPROVES the wind index. The obvious next move is to remove all four.
This measures that, and the 30 intermediate possibilities, because
"drop the four" and "drop the best-scoring four" are different claims and
only one of them was actually asked for.

What this is NOT
----------------
Not a refit. Within every subset the SHIPPED relative weights are kept -
0.30 / 0.20 / 0.15 / 0.20 / 0.15 - so nothing is fitted to the outcome.
``fit_composite_weights.py`` already refitted these and was rejected;
dropping terms is a far weaker intervention and correspondingly harder to
overfit. But CHOOSING which to drop is still selection, so the headline
number below is an out-of-fold one: the subset is picked on the training
years and scored on the held-out year, never on the rows that chose it.

The arithmetic that makes one answer predictable
-----------------------------------------------
AUC is invariant under monotone transforms, and so are both the logistic
and the min-max normalisation. A one-term index is therefore a relabelling
of that term and MUST score exactly what the term scores. The pressure-only
row below is not evidence of anything; it is the identity, and it is
reported because seeing it come out equal is the check that this harness
agrees with the pipeline.

Usage::

    python examples/measure_wind_term_subsets.py
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from validate_wind_asos import CONVECTIVE, OUTPUT, SYNOPTIC, labels, select_counties

from hazard_platform.validation import metrics as M
from hazard_platform.validation import splits as S

#: The five terms, their gold column, and the weight the model ships.
TERMS: tuple[tuple[str, str, float], ...] = (
    ("pressure",   "dynamic_pressure_pa",     0.30),
    ("exceedance", "exceedance_count_7d",     0.20),
    ("variability", "variability_7d",         0.15),
    ("cumulative", "windowed_cumulative_7d",  0.20),
    ("fatigue",    "fatigue_damage",          0.15),
)

ARMS = ("gridmet_daily", "asos_daily", "asos_hourly")

#: Raw inputs every subset has to beat to justify keeping an index at all.
BASELINES = {
    "gridMET wind_speed_max": "gridmet_wind_speed_max",
    "gridMET precipitation": "gridmet_precipitation",
    "ASOS peak gust": "asos_peak_gust",
    "ASOS peak sustained": "asos_peak_wind",
}


def minmax(values: np.ndarray) -> np.ndarray:
    """Min-max to [0, 1], flat where the term does not vary."""
    array = np.asarray(values, dtype=np.float64)
    low, high = np.nanmin(array), np.nanmax(array)
    if not np.isfinite(low) or not np.isfinite(high) or high - low < 1e-12:
        return np.zeros_like(array)
    return (array - low) / (high - low)


def subset_score(
    normed: dict[str, np.ndarray], subset: tuple[str, ...],
) -> np.ndarray:
    """The shipped weighted sum restricted to ``subset``.

    No renormalisation: AUC is scale-invariant, so only the RELATIVE
    weights inside the subset matter, and those are the shipped ones.
    """
    weights = {name: w for name, _, w in TERMS}
    return sum(weights[name] * normed[name] for name in subset)


def all_subsets() -> list[tuple[str, ...]]:
    """Every non-empty subset of the five terms, 31 of them."""
    names = [name for name, _, _ in TERMS]
    out: list[tuple[str, ...]] = []
    for size in range(1, len(names) + 1):
        out.extend(itertools.combinations(names, size))
    return out


def build_sample() -> pd.DataFrame:
    """The committed footprint, with both labels attached."""
    sample = pd.read_parquet(OUTPUT / "sample.parquet")
    sample["date"] = pd.to_datetime(sample["date"])
    counties = select_counties(("OK", "KS"), 25)
    years = range(int(sample["year"].min()), int(sample["year"].max()) + 1)
    for tag, types in (("synoptic", SYNOPTIC), ("convective", CONVECTIVE)):
        flags = labels(counties, types, years)
        flags["date"] = pd.to_datetime(flags["date"])
        flags = flags.rename(columns={"event": f"event__{tag}"})
        sample = sample.merge(flags, on=["fips", "date"], how="left")
        sample[f"event__{tag}"] = (
            sample[f"event__{tag}"].fillna(0).astype(int)
        )
    return sample


def measure(sample: pd.DataFrame, arm: str, tag: str) -> pd.DataFrame:
    """Every subset for one arm against one label."""
    y = sample[f"event__{tag}"].to_numpy()
    columns = {name: f"{arm}__{col}" for name, col, _ in TERMS}
    missing = [c for c in columns.values() if c not in sample.columns]
    if missing:
        raise RuntimeError(f"{arm}: sample lacks {missing}")
    normed = {
        name: minmax(sample[col].to_numpy()) for name, col in columns.items()
    }
    rows = []
    for subset in all_subsets():
        score = subset_score(normed, subset)
        by_year = S.blocked_scores(y, score, sample["year"], M.roc_auc)
        by_state = S.blocked_scores(y, score, sample["state"], M.roc_auc)
        rows.append({
            "arm": arm, "label": tag,
            "n_terms": len(subset),
            "subset": "+".join(subset),
            "auc": M.roc_auc(y, score),
            "ap": M.average_precision(y, score),
            "auc_by_year_mean": S.summarise(by_year)["mean"],
            "auc_by_year_std": S.summarise(by_year)["std"],
            "auc_by_state_mean": S.summarise(by_state)["mean"],
        })
    return pd.DataFrame(rows)


def out_of_fold_selection(
    sample: pd.DataFrame, arm: str, tag: str,
) -> dict:
    """Pick the subset on the training years, score on the held-out year.

    This is the number that answers "would dropping terms have helped",
    as opposed to "which drop looks best in hindsight". With 31 candidates
    and - on the synoptic label - 43 events, the in-sample winner is
    substantially a story about which fold the events fell in.
    """
    y_all = sample[f"event__{tag}"].to_numpy()
    columns = {name: f"{arm}__{col}" for name, col, _ in TERMS}
    years = sorted(sample["year"].unique())
    picked, scores_held = [], []
    for held in years:
        train = sample["year"] != held
        test = ~train
        if y_all[test.to_numpy()].sum() == 0:
            continue
        # Normalise on the TRAINING rows only, then apply those bounds to
        # the held-out rows - otherwise the test fold's own min and max
        # leak into its features.
        bounds, normed_train, normed_test = {}, {}, {}
        for name, col in columns.items():
            values = sample[col].to_numpy(dtype=float)
            low = np.nanmin(values[train.to_numpy()])
            high = np.nanmax(values[train.to_numpy()])
            span = high - low if high - low > 1e-12 else 1.0
            bounds[name] = (low, span)
            normed_train[name] = (values[train.to_numpy()] - low) / span
            normed_test[name] = (values[test.to_numpy()] - low) / span
        best, best_auc = None, -np.inf
        for subset in all_subsets():
            auc = M.roc_auc(
                y_all[train.to_numpy()], subset_score(normed_train, subset),
            )
            if np.isfinite(auc) and auc > best_auc:
                best, best_auc = subset, auc
        held_auc = M.roc_auc(
            y_all[test.to_numpy()], subset_score(normed_test, best),
        )
        picked.append((held, "+".join(best), held_auc))
        scores_held.append(held_auc)
    return {
        "arm": arm, "label": tag,
        "folds": picked,
        "mean_held_out_auc": float(np.nanmean(scores_held)),
    }


def main() -> int:
    """Measure every subset, then report what survives selection."""
    sample = build_sample()
    print(f"footprint: {len(sample):,} county-days, "
          f"{sample['fips'].nunique()} counties, "
          f"{sample['year'].nunique()} years")
    for tag in ("synoptic", "convective"):
        print(f"  {tag}: {int(sample[f'event__{tag}'].sum())} event-days")

    tables = []
    for tag in ("synoptic", "convective"):
        y = sample[f"event__{tag}"].to_numpy()
        print(f"\n{'=' * 72}\n{tag.upper()}\n{'=' * 72}")
        print("raw inputs, on these same rows:")
        best_raw, best_raw_auc = None, -np.inf
        for name, col in BASELINES.items():
            if col not in sample.columns:
                continue
            auc = M.roc_auc(y, sample[col].to_numpy(dtype=float))
            print(f"  {name:28s} {auc:7.4f}")
            if auc > best_raw_auc:
                best_raw, best_raw_auc = name, auc

        for arm in ARMS:
            table = measure(sample, arm, tag)
            tables.append(table)
            shipped = table[table["subset"] ==
                            "pressure+exceedance+variability+cumulative+fatigue"]
            solo = table[table["subset"] == "pressure"]
            ranked = table.sort_values("auc", ascending=False)
            print(f"\n  --- {arm} ---")
            print(f"  {'subset':52s} {'AUC':>7s} {'byYr':>7s} {'sd':>6s}")
            for _, row in ranked.head(6).iterrows():
                print(f"  {row['subset']:52s} {row['auc']:7.4f} "
                      f"{row['auc_by_year_mean']:7.4f} "
                      f"{row['auc_by_year_std']:6.4f}")
            print(f"  {'...':52s}")
            for _, row in ranked.tail(2).iterrows():
                print(f"  {row['subset']:52s} {row['auc']:7.4f} "
                      f"{row['auc_by_year_mean']:7.4f} "
                      f"{row['auc_by_year_std']:6.4f}")
            ship_auc = float(shipped["auc"].iloc[0])
            solo_auc = float(solo["auc"].iloc[0])
            top = ranked.iloc[0]
            print(f"  shipped five terms      {ship_auc:7.4f}")
            print(f"  pressure alone          {solo_auc:7.4f}  "
                  f"({solo_auc - ship_auc:+.4f} vs shipped)")
            print(f"  best in-sample subset   {float(top['auc']):7.4f}  "
                  f"({top['subset']})")
            oof = out_of_fold_selection(sample, arm, tag)
            print(f"  OUT-OF-FOLD selection   {oof['mean_held_out_auc']:7.4f}")
            for year, subset, auc in oof["folds"]:
                print(f"      {year} held out: chose {subset} -> {auc:.4f}")
            print(f"  best RAW input          {best_raw_auc:7.4f} "
                  f"({best_raw})")
            verdict = (
                "beats every raw input" if solo_auc > best_raw_auc
                else f"STILL LOSES to {best_raw}"
            )
            print(f"  => pressure alone {verdict}")

    combined = pd.concat(tables, ignore_index=True)
    destination = OUTPUT / "term_subsets.csv"
    combined.to_csv(destination, index=False)
    print(f"\nwrote {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
