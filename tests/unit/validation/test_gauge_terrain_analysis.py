"""Tests for the cell-scale gauge analysis.

This is the one test in the terrain work that can ask the question the
county-level fits could not. The county footprint is a median of 50 km, and
aggregating terrain over it destroys what the DEM measures - per H3 res-9 cell
hillslope position and routed flow carry over 99 % of their variance
independently of elevation and slope, while per county ``heat_load_index`` is
97.9 % latitude. The gauges are the only observed outcome in the platform
defined at cell scale.

The per-gauge logistic slope is new mathematics here, so it is tested against
cases with known answers, including the three ways it can fail to be
identified: no events, no variation in the predictor, and separation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples"))

analyse = pytest.importorskip("analyse_gauge_terrain")


@pytest.mark.unit
class TestLogisticSlope:
    def test_a_known_slope_is_recovered(self) -> None:
        """Simulated from a logistic with a known coefficient, on standardised
        rainfall, so the recovered slope is per standard deviation."""
        rng = np.random.default_rng(3)
        x = rng.normal(0.0, 1.0, 20_000)
        true = 1.5
        probability = 1.0 / (1.0 + np.exp(-(-2.0 + true * x)))
        y = (rng.random(x.size) < probability).astype(float)
        got = analyse.logistic_slope(x, y)
        assert got == pytest.approx(true, rel=0.08)

    def test_a_flashier_basin_gets_a_steeper_slope(self) -> None:
        """The property the whole analysis rests on: the statistic has to order
        basins by how sharply they convert rain into high flow."""
        rng = np.random.default_rng(5)
        x = rng.normal(0.0, 1.0, 8000)

        def simulate(coefficient: float) -> float:
            probability = 1.0 / (1.0 + np.exp(-(-2.5 + coefficient * x)))
            y = (rng.random(x.size) < probability).astype(float)
            return analyse.logistic_slope(x, y)

        assert simulate(2.0) > simulate(0.5)

    def test_the_slope_is_scale_free_in_the_predictor(self) -> None:
        """Rainfall is standardised inside the fit, so a gauge in a wet climate
        and one in a dry climate are comparable. Without that, the slope would
        mostly measure the local rainfall variance."""
        rng = np.random.default_rng(7)
        x = rng.normal(10.0, 4.0, 10_000)
        probability = 1.0 / (1.0 + np.exp(-(-2.0 + 0.3 * (x - 10.0))))
        y = (rng.random(x.size) < probability).astype(float)
        assert analyse.logistic_slope(x, y) == pytest.approx(
            analyse.logistic_slope(x * 25.0, y), rel=1e-6,
        )

    def test_no_events_is_not_identified(self) -> None:
        x = np.linspace(0.0, 50.0, 100)
        assert np.isnan(analyse.logistic_slope(x, np.zeros(100)))

    def test_all_events_is_not_identified(self) -> None:
        x = np.linspace(0.0, 50.0, 100)
        assert np.isnan(analyse.logistic_slope(x, np.ones(100)))

    def test_a_constant_predictor_is_not_identified(self) -> None:
        rng = np.random.default_rng(11)
        y = (rng.random(200) < 0.2).astype(float)
        assert np.isnan(analyse.logistic_slope(np.full(200, 7.0), y))

    def test_perfect_separation_returns_a_number_or_nan_but_never_raises(self) -> None:
        """Separation sends the maximum-likelihood slope to infinity. Whatever
        comes back must not be a crash or an infinity leaking into a
        correlation downstream."""
        x = np.concatenate([np.zeros(50), np.ones(50) * 100.0])
        y = np.concatenate([np.zeros(50), np.ones(50)])
        got = analyse.logistic_slope(x, y)
        assert np.isnan(got) or np.isfinite(got)

    def test_nan_rows_are_dropped_rather_than_poisoning_the_fit(self) -> None:
        rng = np.random.default_rng(13)
        x = rng.normal(0.0, 1.0, 5000)
        probability = 1.0 / (1.0 + np.exp(-(-2.0 + 1.0 * x)))
        y = (rng.random(x.size) < probability).astype(float)
        dirty = x.copy()
        dirty[:50] = np.nan
        assert analyse.logistic_slope(dirty, y) == pytest.approx(
            analyse.logistic_slope(x[50:], y[50:]), rel=0.15,
        )


def _gauge_days(n_gauges: int = 12, days: int = 400, seed: int = 17) -> pd.DataFrame:
    """Gauge-days where flashiness is driven by a terrain variable."""
    rng = np.random.default_rng(seed)
    rows = []
    for index in range(n_gauges):
        hand = 2.0 + 40.0 * index / max(n_gauges - 1, 1)
        # Low ground above the channel is flashy; high ground is not.
        coefficient = 2.5 - 0.05 * hand
        rain = rng.gamma(1.5, 4.0, days)
        standardised = (rain - rain.mean()) / rain.std()
        probability = 1.0 / (1.0 + np.exp(-(-2.5 + coefficient * standardised)))
        rows.append(pd.DataFrame({
            "h3_index_res9": f"cell{index:03d}",
            "state": f"S{index % 3}",
            # A real date axis: the lag search shifts precipitation in time, so
            # the rows have to have an order for that to mean anything.
            "date": pd.date_range("2019-01-01", periods=days, freq="D"),
            "precipitation": rain,
            "high_flow": rng.random(days) < probability,
            "flood__flood_hazard_index": probability + rng.normal(0, 0.05, days),
            "hand_m": hand,
        }))
    return pd.concat(rows, ignore_index=True)


@pytest.mark.unit
class TestSeparationIsDetected:
    """An unguarded Newton loop returned -308.65 on one Colorado gauge.

    Two outliers like that flattened every correlation computed downstream,
    which is the dangerous shape of this failure: the analysis still produced a
    full table of plausible-looking near-zero numbers.
    """

    def test_a_separated_fit_returns_nan_rather_than_a_huge_slope(self) -> None:
        x = np.concatenate([np.zeros(80), np.full(80, 50.0)])
        y = np.concatenate([np.zeros(80), np.ones(80)])
        got = analyse.logistic_slope(x, y)
        assert np.isnan(got) or abs(got) <= analyse.MAX_PLAUSIBLE_SLOPE

    def test_no_returned_slope_ever_exceeds_the_plausible_bound(self) -> None:
        rng = np.random.default_rng(23)
        for _ in range(40):
            x = rng.normal(0.0, 1.0, 200)
            y = (rng.random(200) < 1.0 / (1.0 + np.exp(-(-2.0 + 6.0 * x)))).astype(float)
            got = analyse.logistic_slope(x, y)
            assert np.isnan(got) or abs(got) <= analyse.MAX_PLAUSIBLE_SLOPE

    def test_a_well_identified_fit_is_unaffected_by_the_guards(self) -> None:
        rng = np.random.default_rng(29)
        x = rng.normal(0.0, 1.0, 20_000)
        y = (rng.random(x.size) < 1.0 / (1.0 + np.exp(-(-2.0 + 1.2 * x)))).astype(float)
        assert analyse.logistic_slope(x, y) == pytest.approx(1.2, rel=0.08)


@pytest.mark.unit
class TestLagSearch:
    """Measuring at lag 0 only was wrong, and the data said so.

    Median same-day response by state came out NEGATIVE in Rhode Island
    (-0.015, 56 % of gauges) and Massachusetts (-0.007, 53 %) - not in the
    snowmelt West, as the obvious guess would have it. Those basins are slow
    and groundwater-fed, so a lag-0 statistic reads their response as absent
    rather than as delayed.
    """

    def test_a_lagged_response_is_found_at_its_true_lag(self) -> None:
        rng = np.random.default_rng(31)
        days = 6000
        rain = rng.gamma(1.5, 4.0, days)
        standardised = (rain - rain.mean()) / rain.std()
        # High flow responds to rain THREE days earlier.
        driver = np.concatenate([np.zeros(3), standardised[:-3]])
        y = (rng.random(days) < 1.0 / (1.0 + np.exp(-(-2.5 + 2.0 * driver)))).astype(float)
        peak, lag = analyse.best_lag_response(rain, y)
        assert lag == pytest.approx(3.0)
        assert peak > 1.0

    def test_a_same_day_basin_peaks_at_lag_zero(self) -> None:
        rng = np.random.default_rng(37)
        days = 6000
        rain = rng.gamma(1.5, 4.0, days)
        standardised = (rain - rain.mean()) / rain.std()
        y = (rng.random(days) < 1.0 / (1.0 + np.exp(-(-2.5 + 2.0 * standardised)))).astype(float)
        _, lag = analyse.best_lag_response(rain, y)
        assert lag == pytest.approx(0.0)

    def test_the_peak_is_at_least_the_same_day_response(self) -> None:
        """Taking the maximum over lags cannot do worse than lag 0 alone, which
        is the whole reason the search is an improvement rather than a change."""
        rng = np.random.default_rng(41)
        days = 3000
        rain = rng.gamma(1.5, 4.0, days)
        y = (rng.random(days) < 0.1).astype(float)
        same_day = analyse.logistic_slope(rain, y)
        peak, _ = analyse.best_lag_response(rain, y)
        if np.isfinite(same_day) and np.isfinite(peak):
            assert peak >= same_day - 1e-9

    def test_no_identifiable_lag_returns_nan_for_both(self) -> None:
        peak, lag = analyse.best_lag_response(
            np.full(100, 5.0), np.zeros(100),
        )
        assert np.isnan(peak)
        assert np.isnan(lag)


@pytest.mark.unit
class TestPerGaugeResponse:
    def test_each_gauge_gets_one_row(self) -> None:
        frame = _gauge_days()
        got = analyse.per_gauge_response(frame)
        assert len(got) == frame["h3_index_res9"].nunique()
        assert set(got.columns) >= {
            "h3_index_res9", "state", "events", "flashiness",
            "model_auc", "precip_auc",
        }

    def test_an_empty_result_keeps_its_columns(self) -> None:
        """So a downstream reference reports "no gauge qualified" rather than a
        KeyError that reads as a missing column."""
        frame = _gauge_days(n_gauges=2, days=40)
        frame["high_flow"] = False
        got = analyse.per_gauge_response(frame)
        assert got.empty
        assert "flashiness" in got.columns

    def test_a_gauge_with_too_few_events_is_dropped(self) -> None:
        """A per-gauge logistic on three events is noise with a number attached."""
        # Enough days that the OTHER gauges qualify, so the test shows a
        # selective drop rather than an empty result.
        frame = _gauge_days(n_gauges=4, days=600)
        frame.loc[frame["h3_index_res9"] == "cell000", "high_flow"] = False
        frame.loc[frame.index[:2], "high_flow"] = True
        got = analyse.per_gauge_response(frame)
        assert "cell000" not in set(got["h3_index_res9"])

    def test_flashiness_tracks_the_terrain_that_generated_it(self) -> None:
        """End to end: the statistic has to recover a mechanism that is there.

        A test that only checked it runs could not tell this analysis from one
        that returns noise.
        """
        frame = _gauge_days(n_gauges=16, days=800)
        response = analyse.per_gauge_response(frame)
        terrain = frame.groupby("h3_index_res9")["hand_m"].first().reset_index()
        joined = response.merge(terrain, on="h3_index_res9")
        r = np.corrcoef(joined["hand_m"], joined["flashiness"])[0, 1]
        assert r < -0.7, f"flashiness did not track HAND (r={r:.2f})"


@pytest.mark.unit
class TestExplain:
    def test_a_parameter_with_no_expected_sign_is_not_tested(self) -> None:
        """Sign 0 means "no mechanism", and a parameter with no mechanism must
        not be reported with a correlation that invites interpretation."""
        # explain() needs at least 20 gauges before it will report a number.
        frame = _gauge_days(n_gauges=24, days=400)
        response = analyse.per_gauge_response(frame)
        terrain = frame.groupby("h3_index_res9")["hand_m"].first().reset_index()
        joined = response.merge(terrain, on="h3_index_res9")
        joined["elevation_m"] = np.arange(len(joined), dtype=float)
        table = analyse.explain(
            joined, "flashiness",
            {"hand_m": (-1, "stated"), "elevation_m": (0, "no mechanism")},
        )
        assert set(table["parameter"]) == {"hand_m"}

    def test_the_expected_sign_is_reported_against_the_measurement(self) -> None:
        frame = _gauge_days(n_gauges=24, days=600)
        response = analyse.per_gauge_response(frame)
        terrain = frame.groupby("h3_index_res9")["hand_m"].first().reset_index()
        joined = response.merge(terrain, on="h3_index_res9")
        table = analyse.explain(joined, "flashiness", {"hand_m": (-1, "stated")})
        row = table.iloc[0]
        assert row["r"] < 0
        assert bool(row["sign_as_expected"])

    def test_a_within_state_correlation_is_reported_alongside_the_raw_one(self) -> None:
        """A correlation across ten states picks up the geography separating
        them; the within-state average is the one to read."""
        frame = _gauge_days(n_gauges=24, days=500)
        response = analyse.per_gauge_response(frame)
        terrain = frame.groupby("h3_index_res9")["hand_m"].first().reset_index()
        joined = response.merge(terrain, on="h3_index_res9")
        table = analyse.explain(joined, "flashiness", {"hand_m": (-1, "stated")})
        assert "r_within_state" in table.columns
        assert np.isfinite(table["r_within_state"].iloc[0])

    def test_too_few_gauges_reports_nothing_rather_than_a_number(self) -> None:
        frame = _gauge_days(n_gauges=4, days=300)
        response = analyse.per_gauge_response(frame)
        terrain = frame.groupby("h3_index_res9")["hand_m"].first().reset_index()
        joined = response.merge(terrain, on="h3_index_res9")
        table = analyse.explain(joined, "flashiness", {"hand_m": (-1, "stated")})
        assert table.empty
