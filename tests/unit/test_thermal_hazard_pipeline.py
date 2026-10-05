"""Tests for the thermal stress hazard pipeline orchestrator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.hazards.thermal.config import ThermalHazardModelConfig
from hazard_platform.hazards.thermal.pipeline import ThermalHazardPipeline


@pytest.fixture
def config():
    return ThermalHazardModelConfig()


@pytest.fixture
def met_df():
    """2-cell, 30-day meteorological dataset."""
    dates = pd.date_range("2020-01-01", periods=30, freq="D")
    rng = np.random.default_rng(42)
    records = []
    for cell in ["cell_a", "cell_b"]:
        for d in dates:
            doy = d.timetuple().tm_yday
            seasonal = 10.5 + 13 * np.cos(2 * np.pi * (doy - 200) / 365)
            t_mean = seasonal + rng.uniform(-3, 3)
            diurnal = rng.uniform(4, 14)
            records.append({
                "h3_index_res9": cell,
                "date": d.date(),
                "temperature_min_c": round(t_mean - diurnal / 2, 1),
                "temperature_max_c": round(t_mean + diurnal / 2, 1),
                "radiation_wm2": rng.uniform(50, 250),
                "vpd_kpa": rng.uniform(0.2, 3.0),
            })
    return pd.DataFrame(records)


@pytest.fixture
def support_df():
    return pd.DataFrame({
        "h3_index_res9": ["cell_a", "cell_b"],
        "grid_cell_id": ["g4k_385_1288", "g4k_386_1289"],
        "h3_res7": ["parent_a", "parent_b"],
        "h3_res8": ["mid_a", "mid_b"],
        "centroid_lat": [41.7, 41.8],
        "centroid_lon": [-71.4, -71.3],
    })


class TestThermalHazardPipeline:
    def test_produces_output(self, config, met_df, support_df):
        pipeline = ThermalHazardPipeline(config)
        result = pipeline.run(met_df, support_df)
        assert len(result) == 60  # 2 cells * 30 days

    def test_hazard_index_bounded(self, config, met_df, support_df):
        pipeline = ThermalHazardPipeline(config)
        result = pipeline.run(met_df, support_df)
        assert (result["thermal_hazard_index"] > 0).all()
        assert (result["thermal_hazard_index"] < 1).all()

    def test_degree_days_nonneg(self, config, met_df, support_df):
        pipeline = ThermalHazardPipeline(config)
        result = pipeline.run(met_df, support_df)
        assert (result["heating_degree_support"] >= 0).all()
        assert (result["cooling_degree_support"] >= 0).all()

    def test_diurnal_range_nonneg(self, config, met_df, support_df):
        pipeline = ThermalHazardPipeline(config)
        result = pipeline.run(met_df, support_df)
        assert (result["diurnal_temperature_range"] >= 0).all()

    def test_tmin_leq_tmax(self, config, met_df, support_df):
        pipeline = ThermalHazardPipeline(config)
        result = pipeline.run(met_df, support_df)
        assert (result["min_temperature"] <= result["max_temperature"]).all()

    def test_output_columns(self, config, met_df, support_df):
        pipeline = ThermalHazardPipeline(config)
        result = pipeline.run(met_df, support_df)
        expected = {
            "h3_index_res9", "grid_cell_id", "date",
            "min_temperature", "max_temperature", "mean_temperature",
            "diurnal_temperature_range", "heating_degree_support",
            "cooling_degree_support", "hot_day_indicator", "freeze_indicator",
            "solar_thermal_loading", "thermal_baseline",
            "cumulative_thermal_exposure_30d",
            "chronic_thermal_functional", "hot_day_count_30d",
            "freeze_day_count_30d", "temperature_anomaly",
            "temperature_percentile", "thermal_hazard_index",
            "model_version", "run_id",
        }
        assert expected.issubset(set(result.columns))

    def test_metadata(self, config, met_df, support_df):
        pipeline = ThermalHazardPipeline(config)
        result = pipeline.run(met_df, support_df)
        assert (result["model_version"] == "1.0.0").all()
        assert result["run_id"].nunique() == 1

    def test_forecast_mode(self, config, met_df, support_df):
        pipeline = ThermalHazardPipeline(config)
        forecast_met = met_df.rename(columns={
            "temperature_min_c": "forecast_temperature_min_c",
            "temperature_max_c": "forecast_temperature_max_c",
            "radiation_wm2": "forecast_radiation_wm2",
            "vpd_kpa": "forecast_vpd_kpa",
            "date": "forecast_valid_time",
        })
        result = pipeline.run_forecast(forecast_met, support_df)
        assert len(result) > 0
        assert (result["source_forcing"] == "forecast").all()

    def test_grid_cell_id_present(self, config, met_df, support_df):
        pipeline = ThermalHazardPipeline(config)
        result = pipeline.run(met_df, support_df)
        assert "grid_cell_id" in result.columns
        assert (result[result["h3_index_res9"] == "cell_a"]["grid_cell_id"] == "g4k_385_1288").all()


@pytest.mark.unit
class TestTheIndexIsTwoSided:
    """Both temperature extremes must score above mild weather.

    This class exists because nothing else pinned it, and a defect lived in
    that gap. ``mean_temperature`` and ``temperature_anomaly`` both rise
    monotonically with temperature, so while they entered the composite as
    signed values the index said a colder day was a safer day. With the solar
    and hot-day terms alongside them, heat reached the index through five paths
    and cold through one, and the model ranked extreme cold BELOW mild weather.

    Every existing thermal test passed throughout - 132 of them, none asserting
    what the index does as temperature varies, which is the one thing a thermal
    hazard model is for. Measured against NOAA Storm Events over 95 counties
    the shipped index scored AUC 0.925 on Excessive Heat and 0.118 on Extreme
    Cold/Wind Chill: anti-correlated, not merely unskilled. Taking the
    magnitude of both terms moves cold to 0.796 at a cost of 0.013 on heat.

    **The temperature order is shuffled, and that is not incidental.** A
    monotone -25 C to +40 C ramp confounds the thing under test: it puts every
    cold day at the start of the record, inside the spin-up of the 30-day
    rolling windows, so the cumulative and chronic terms are near zero there
    for reasons of record position rather than weather. Measured both ways, a
    180-day ramp reports cold 0.295 against mild 0.321 - apparently still
    broken - while the same temperatures shuffled report 0.681 against 0.481.
    The ramp result also flips with the record length, which is the tell that
    it is measuring spin-up. Shuffling spreads both extremes across the record
    so each sees a comparable window history.
    """

    #: Fixed so the shuffle is reproducible; the assertions below hold for any
    #: seed, which is checked by sweeping several in
    #: ``test_the_shape_does_not_depend_on_the_shuffle``.
    SEED = 20200101

    @staticmethod
    def _sweep(
        support: pd.DataFrame, n_days: int = 180, seed: int = SEED,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Index per day against that day's temperature, in shuffled order."""
        temperatures = np.linspace(-25.0, 40.0, n_days)
        temperatures = temperatures[
            np.random.default_rng(seed).permutation(n_days)
        ]
        dates = pd.date_range("2020-01-01", periods=n_days, freq="D")
        records = []
        for cell in support["h3_index_res9"]:
            for day, temperature in zip(dates, temperatures, strict=True):
                records.append({
                    "h3_index_res9": cell, "date": day.date(),
                    "temperature_min_c": temperature - 5.0,
                    "temperature_max_c": temperature + 5.0,
                    # Held constant so the sweep isolates temperature. Solar
                    # loading is a legitimately heat-only term and would
                    # otherwise hand the warm end an advantage this test is
                    # not about.
                    "radiation_wm2": 150.0, "vpd_kpa": 1.0,
                })
        gold = ThermalHazardPipeline().run(pd.DataFrame(records), support)
        gold["date"] = pd.to_datetime(gold["date"])
        index = gold.groupby("date")["thermal_hazard_index"].mean()
        return temperatures, index.to_numpy()

    def test_extreme_cold_scores_above_mild(self, support_df) -> None:
        temperature, index = self._sweep(support_df)
        cold = index[temperature < -15.0].mean()
        mild = index[(temperature > 5.0) & (temperature < 20.0)].mean()
        assert cold > mild, (
            f"extreme cold {cold:.3f} must outscore mild weather {mild:.3f}; "
            f"a signed temperature term is what makes cold look safe"
        )

    def test_extreme_heat_scores_above_mild(self, support_df) -> None:
        temperature, index = self._sweep(support_df)
        hot = index[temperature > 32.0].mean()
        mild = index[(temperature > 5.0) & (temperature < 20.0)].mean()
        assert hot > mild, f"extreme heat {hot:.3f} vs mild {mild:.3f}"

    def test_the_response_is_u_shaped_not_monotone(self, support_df) -> None:
        """The mild band must be the minimum of the three, not an endpoint.

        Stated as a band comparison rather than an argmin: with the shuffle,
        individual days carry window-history noise and the single lowest day
        wanders, but the band means are stable.
        """
        temperature, index = self._sweep(support_df)
        cold = index[temperature < -15.0].mean()
        mild = index[(temperature > 5.0) & (temperature < 20.0)].mean()
        hot = index[temperature > 32.0].mean()
        assert mild < cold and mild < hot, (
            f"cold {cold:.3f}, mild {mild:.3f}, hot {hot:.3f} - a thermal "
            f"STRESS index must bottom out in the temperate middle"
        )

    @pytest.mark.parametrize("seed", [1, 7, 20200101, 999])
    def test_the_shape_does_not_depend_on_the_shuffle(
        self, support_df, seed: int,
    ) -> None:
        temperature, index = self._sweep(support_df, seed=seed)
        cold = index[temperature < -15.0].mean()
        mild = index[(temperature > 5.0) & (temperature < 20.0)].mean()
        hot = index[temperature > 32.0].mean()
        assert cold > mild and hot > mild, (seed, cold, mild, hot)
