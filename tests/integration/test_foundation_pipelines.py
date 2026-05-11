"""End-to-end tests for foundation engine pipelines.

Pipelines are pure pandas/numpy. These tests do not require Spark — the
Spark orchestration lives in ``jobs/run_foundation_*.py`` and will grow its
own integration tests when those scripts are fleshed out.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.foundation._base import VALID_MODES
from hazard_platform.foundation.climatology import (
    ClimatologyFoundationConfig,
    ClimatologyFoundationPipeline,
)
from hazard_platform.foundation.energy_balance import (
    EnergyBalanceFoundationConfig,
    EnergyBalanceFoundationPipeline,
)
from hazard_platform.foundation.forecast import (
    ForecastFoundationConfig,
    ForecastFoundationPipeline,
)
from hazard_platform.foundation.terrain import TerrainFoundationPipeline
from hazard_platform.foundation.terrain.config import TerrainFoundationConfig
from hazard_platform.foundation.terrain.schemas import TABLE_SCHEMAS as TERRAIN_TABLE_SCHEMAS


def _silver_terrain_fixture(n: int = 6) -> pd.DataFrame:
    """Build a minimal silver.terrain-shaped DataFrame for n cells."""
    rng = np.random.default_rng(0)
    snapshot = pd.Timestamp("2026-01-01").date()
    return pd.DataFrame(
        {
            "h3_index_res9": [f"89283473{i:03d}ffffff" for i in range(n)],
            "grid_cell_id": [f"cell_{i:03d}" for i in range(n)],
            "h3_res7": [f"872834{i:02d}ff" for i in range(n)],
            "h3_res8": [f"88283473{i:02d}ff" for i in range(n)],
            "centroid_lat": rng.uniform(41.2, 41.9, n),
            "centroid_lon": rng.uniform(-71.8, -71.2, n),
            "elevation_m": rng.uniform(0, 200, n),
            "slope_deg": rng.uniform(0, 20, n),
            "aspect_deg": rng.uniform(0, 360, n),
            "valid_from": snapshot,
        }
    )


def _silver_landcover_fixture(terrain: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    nlcd_pool = np.array([11, 21, 22, 41, 42, 71, 82, 90, 95])
    return pd.DataFrame(
        {
            "h3_index_res9": terrain["h3_index_res9"].to_numpy(),
            "nlcd_class": rng.choice(nlcd_pool, len(terrain)),
        }
    )


def _silver_coast_fixture(terrain: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(2)
    return pd.DataFrame(
        {
            "h3_index_res9": terrain["h3_index_res9"].to_numpy(),
            "distance_to_coast_km": rng.uniform(0, 30, len(terrain)),
        }
    )


@pytest.mark.integration
class TestTerrainFoundationPipeline:
    @pytest.fixture
    def terrain_df(self) -> pd.DataFrame:
        return _silver_terrain_fixture(n=6)

    @pytest.fixture
    def landcover_df(self, terrain_df: pd.DataFrame) -> pd.DataFrame:
        return _silver_landcover_fixture(terrain_df)

    @pytest.fixture
    def coast_df(self, terrain_df: pd.DataFrame) -> pd.DataFrame:
        return _silver_coast_fixture(terrain_df)

    def test_produces_all_13_tables(
        self,
        terrain_df: pd.DataFrame,
        landcover_df: pd.DataFrame,
        coast_df: pd.DataFrame,
    ) -> None:
        outputs = TerrainFoundationPipeline().run(terrain_df, landcover_df, coast_df)
        assert set(outputs.keys()) == set(TERRAIN_TABLE_SCHEMAS.keys())
        assert len(outputs) == 13

    def test_row_count_matches_cell_count(
        self,
        terrain_df: pd.DataFrame,
        landcover_df: pd.DataFrame,
        coast_df: pd.DataFrame,
    ) -> None:
        outputs = TerrainFoundationPipeline().run(terrain_df, landcover_df, coast_df)
        expected_n = len(terrain_df)
        for name, df in outputs.items():
            assert len(df) == expected_n, f"{name} had {len(df)} rows, expected {expected_n}"

    def test_output_has_canonical_envelope(
        self,
        terrain_df: pd.DataFrame,
        landcover_df: pd.DataFrame,
        coast_df: pd.DataFrame,
    ) -> None:
        outputs = TerrainFoundationPipeline().run(terrain_df, landcover_df, coast_df)
        required_cols = {
            "grid_cell_id", "hex_id", "centroid_lat", "centroid_lon",
            "canonical_crs", "date", "mode", "run_id", "model_version",
            "config_version", "processing_timestamp", "quality_flag",
            "source_forcing",
        }
        for name, df in outputs.items():
            missing = required_cols - set(df.columns)
            assert not missing, f"{name} missing envelope columns: {missing}"
            assert (df["canonical_crs"] == "EPSG:4326").all()
            assert (df["mode"].isin(VALID_MODES)).all()

    def test_value_columns_present_per_table(
        self,
        terrain_df: pd.DataFrame,
        landcover_df: pd.DataFrame,
        coast_df: pd.DataFrame,
    ) -> None:
        outputs = TerrainFoundationPipeline().run(terrain_df, landcover_df, coast_df)
        expected_value_cols = {
            "grid_static_terrain_elevation": {"elevation_m"},
            "grid_static_terrain_slope": {"slope_deg"},
            "grid_static_terrain_aspect": {"aspect_deg"},
            "grid_static_flow_accumulation": {"flow_accumulation"},
            "grid_static_topographic_wetness_index": {"twi"},
            "grid_static_relief_position": {"relief_position"},
            "grid_static_wind_exposure": {"wind_exposure"},
            "grid_static_wind_shelter": {"wind_shelter"},
            "grid_static_solar_exposure": {"solar_exposure"},
            "grid_static_roughness_length": {"z0_m"},
            "grid_static_land_water_class": {"land_water_class"},
            "grid_static_coastal_exposure": {"coastal_exposure", "distance_to_coast_km"},
            "grid_static_open_water_adjacency": {"open_water_fraction"},
        }
        for name, cols in expected_value_cols.items():
            assert cols.issubset(outputs[name].columns), f"{name} missing value cols: {cols}"

    def test_bounded_metrics_in_range(
        self,
        terrain_df: pd.DataFrame,
        landcover_df: pd.DataFrame,
        coast_df: pd.DataFrame,
    ) -> None:
        outputs = TerrainFoundationPipeline().run(terrain_df, landcover_df, coast_df)
        for name, col, lo, hi in [
            ("grid_static_wind_exposure", "wind_exposure", 0.0, 1.0),
            ("grid_static_wind_shelter", "wind_shelter", 0.0, 1.0),
            ("grid_static_solar_exposure", "solar_exposure", 0.0, 1.0),
            ("grid_static_coastal_exposure", "coastal_exposure", 0.0, 1.0),
            ("grid_static_relief_position", "relief_position", -1.0, 1.0),
            ("grid_static_open_water_adjacency", "open_water_fraction", 0.0, 1.0),
        ]:
            values = outputs[name][col].to_numpy()
            assert np.all(values >= lo), f"{name}.{col} below {lo}"
            assert np.all(values <= hi), f"{name}.{col} above {hi}"

    def test_shelter_complements_exposure(
        self,
        terrain_df: pd.DataFrame,
        landcover_df: pd.DataFrame,
        coast_df: pd.DataFrame,
    ) -> None:
        outputs = TerrainFoundationPipeline().run(terrain_df, landcover_df, coast_df)
        exp = outputs["grid_static_wind_exposure"]["wind_exposure"].to_numpy()
        shel = outputs["grid_static_wind_shelter"]["wind_shelter"].to_numpy()
        assert np.allclose(shel, 1.0 - exp)

    def test_empty_inputs_return_empty_dict(self) -> None:
        empty = pd.DataFrame(
            columns=[
                "h3_index_res9", "grid_cell_id", "h3_res7", "h3_res8",
                "centroid_lat", "centroid_lon", "elevation_m", "slope_deg",
                "aspect_deg", "valid_from",
            ]
        )
        lc = pd.DataFrame(columns=["h3_index_res9", "nlcd_class"])
        coast = pd.DataFrame(columns=["h3_index_res9", "distance_to_coast_km"])
        outputs = TerrainFoundationPipeline().run(empty, lc, coast)
        assert outputs == {}

    def test_missing_required_column_raises(
        self,
        landcover_df: pd.DataFrame,
        coast_df: pd.DataFrame,
    ) -> None:
        broken = _silver_terrain_fixture(n=3).drop(columns=["slope_deg"])
        with pytest.raises(KeyError, match="slope_deg"):
            TerrainFoundationPipeline().run(broken, landcover_df, coast_df)

    def test_external_flow_accumulation_is_used(
        self,
        terrain_df: pd.DataFrame,
        landcover_df: pd.DataFrame,
        coast_df: pd.DataFrame,
    ) -> None:
        fa = pd.DataFrame(
            {
                "h3_index_res9": terrain_df["h3_index_res9"].to_numpy(),
                "flow_accumulation": np.array([1.0, 10.0, 100.0, 1.0, 10.0, 100.0]),
            }
        )
        outputs = TerrainFoundationPipeline().run(
            terrain_df, landcover_df, coast_df, flow_accumulation=fa,
        )
        fa_out = (
            outputs["grid_static_flow_accumulation"].sort_values("hex_id").reset_index(drop=True)
        )
        expected = fa.sort_values("h3_index_res9").reset_index(drop=True)
        assert np.allclose(
            fa_out["flow_accumulation"].to_numpy(),
            expected["flow_accumulation"].to_numpy(),
        )

    def test_run_id_stable_within_run(
        self,
        terrain_df: pd.DataFrame,
        landcover_df: pd.DataFrame,
        coast_df: pd.DataFrame,
    ) -> None:
        pipeline = TerrainFoundationPipeline()
        outputs = pipeline.run(terrain_df, landcover_df, coast_df)
        run_ids = {df["run_id"].iloc[0] for df in outputs.values()}
        assert len(run_ids) == 1
        assert next(iter(run_ids)) == pipeline.run_id

    def test_custom_config_propagates(
        self,
        terrain_df: pd.DataFrame,
        landcover_df: pd.DataFrame,
        coast_df: pd.DataFrame,
    ) -> None:
        cfg = TerrainFoundationConfig(config_version="99.0-test", coastal_decay_lambda_km_inv=0.5)
        outputs = TerrainFoundationPipeline(cfg).run(terrain_df, landcover_df, coast_df)
        assert (outputs["grid_static_terrain_elevation"]["config_version"] == "99.0-test").all()
        # Stronger decay -> smaller exposure values for the same distances.
        ce_strong = outputs["grid_static_coastal_exposure"]["coastal_exposure"].to_numpy()
        default_outputs = TerrainFoundationPipeline().run(terrain_df, landcover_df, coast_df)
        ce_default = default_outputs["grid_static_coastal_exposure"]["coastal_exposure"].to_numpy()
        assert np.all(ce_strong <= ce_default + 1e-9)


def _silver_observations_fixture(
    *, n_cells: int = 3, n_days: int = 730, variables: tuple[str, ...] = ("temp", "precip"),
) -> pd.DataFrame:
    """Build a long-format observations frame for the climatology pipeline."""
    rng = np.random.default_rng(0)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    rows = []
    for i in range(n_cells):
        hex_id = f"89283473{i:03d}ffffff"
        for var in variables:
            base = 10.0 if var == "temp" else 2.0
            for d in dates:
                doy = d.dayofyear
                seasonal = base + 8.0 * np.sin(2 * np.pi * doy / 365)
                v = seasonal + rng.standard_normal()
                rows.append(
                    {
                        "h3_index_res9": hex_id,
                        "grid_cell_id": f"cell_{i:03d}",
                        "h3_res7": f"872834{i:02d}ff",
                        "h3_res8": f"88283473{i:02d}ff",
                        "centroid_lat": 41.5,
                        "centroid_lon": -71.5 - 0.01 * i,
                        "date": d,
                        "variable": var,
                        "value": v,
                    }
                )
    return pd.DataFrame(rows)


@pytest.mark.integration
class TestClimatologyFoundationPipeline:
    @pytest.fixture
    def observations(self) -> pd.DataFrame:
        return _silver_observations_fixture(n_cells=3, n_days=730)

    def test_produces_all_8_tables(self, observations: pd.DataFrame) -> None:
        outputs = ClimatologyFoundationPipeline().run(observations, thresholds={"temp": 15.0})
        expected = {
            "grid_monthly_climatology", "grid_seasonal_climatology",
            "grid_daily_anomalies", "grid_daily_percentiles",
            "grid_daily_thresholds", "grid_event_segments",
            "grid_return_period_proxy", "grid_extreme_event_counts",
        }
        assert set(outputs.keys()) == expected

    def test_monthly_climatology_cardinality(self, observations: pd.DataFrame) -> None:
        outputs = ClimatologyFoundationPipeline().run(observations)
        # 3 cells x 2 variables x 12 months
        assert len(outputs["grid_monthly_climatology"]) == 3 * 2 * 12
        assert set(outputs["grid_monthly_climatology"]["month"].unique()) == set(range(1, 13))

    def test_seasonal_climatology_cardinality(self, observations: pd.DataFrame) -> None:
        outputs = ClimatologyFoundationPipeline().run(observations)
        # 3 cells x 2 variables x 4 seasons
        assert len(outputs["grid_seasonal_climatology"]) == 3 * 2 * 4
        assert set(outputs["grid_seasonal_climatology"]["season"].unique()) == {
            "DJF", "MAM", "JJA", "SON",
        }

    def test_anomaly_long_format_matches_input_rows(self, observations: pd.DataFrame) -> None:
        outputs = ClimatologyFoundationPipeline().run(observations)
        assert len(outputs["grid_daily_anomalies"]) == len(observations)

    def test_threshold_table_only_for_thresholded_variables(
        self, observations: pd.DataFrame,
    ) -> None:
        outputs = ClimatologyFoundationPipeline().run(observations, thresholds={"temp": 15.0})
        ts = outputs["grid_daily_thresholds"]
        assert set(ts["variable"].unique()) == {"temp"}
        assert (ts["threshold"] == 15.0).all()
        # No threshold provided -> empty event_segments + extreme_event_counts.
        empty = ClimatologyFoundationPipeline().run(observations)
        assert len(empty["grid_daily_thresholds"]) == 0
        assert len(empty["grid_event_segments"]) == 0
        assert len(empty["grid_extreme_event_counts"]) == 0

    def test_event_segments_have_required_columns(self, observations: pd.DataFrame) -> None:
        outputs = ClimatologyFoundationPipeline().run(observations, thresholds={"temp": 15.0})
        events = outputs["grid_event_segments"]
        assert len(events) > 0
        required = {
            "variable", "event_id", "event_start", "event_end", "duration_days",
            "max_intensity", "cumulative_intensity", "antecedent_state",
            "recovery_period_days",
        }
        assert required.issubset(events.columns)
        # Durations are positive ints.
        assert (events["duration_days"] >= 1).all()

    def test_return_period_one_row_per_cell_variable(
        self, observations: pd.DataFrame,
    ) -> None:
        outputs = ClimatologyFoundationPipeline().run(observations)
        rp = outputs["grid_return_period_proxy"]
        assert len(rp) == 3 * 2
        # RP > 0 by construction.
        assert (rp["return_period_years"] > 0).all()

    def test_canonical_envelope_attached(self, observations: pd.DataFrame) -> None:
        outputs = ClimatologyFoundationPipeline().run(observations, thresholds={"temp": 15.0})
        for name, df in outputs.items():
            if df.empty:
                continue
            assert (df["canonical_crs"] == "EPSG:4326").all(), name
            assert (df["mode"].isin(VALID_MODES)).all(), name
            assert df["run_id"].nunique() == 1, name

    def test_missing_required_column_raises(self) -> None:
        bad = pd.DataFrame({"h3_index_res9": ["x"], "date": [pd.Timestamp("2024-01-01")]})
        with pytest.raises(KeyError, match=r"value|variable"):
            ClimatologyFoundationPipeline().run(bad)

    def test_empty_observations_returns_empty_dict(self) -> None:
        empty = pd.DataFrame(
            columns=[
                "h3_index_res9", "grid_cell_id", "h3_res7", "h3_res8",
                "centroid_lat", "centroid_lon", "date", "variable", "value",
            ]
        )
        assert ClimatologyFoundationPipeline().run(empty) == {}

    def test_custom_config_propagates(self, observations: pd.DataFrame) -> None:
        cfg = ClimatologyFoundationConfig(config_version="42.0-test", event_gap_tolerance_days=3)
        outputs = ClimatologyFoundationPipeline(cfg).run(observations, thresholds={"temp": 15.0})
        # Config version stamped into envelope.
        for name, df in outputs.items():
            if df.empty:
                continue
            assert (df["config_version"] == "42.0-test").all(), name


def _silver_forecast_fixture(
    *, n_cells: int = 2, n_members: int = 5, horizons: tuple[int, ...] = (6, 24, 72, 168, 500),
) -> pd.DataFrame:
    """Build a synthetic forecast frame mixing short / medium / long horizons."""
    rng = np.random.default_rng(0)
    issue = pd.Timestamp("2026-04-25 00:00")
    rows = []
    for i in range(n_cells):
        hex_id = f"89283473{i:03d}ffffff"
        for m in range(n_members):
            for h in horizons:
                rows.append(
                    {
                        "h3_index_res9": hex_id,
                        "grid_cell_id": f"cell_{i:03d}",
                        "h3_res7": f"872834{i:02d}ff",
                        "h3_res8": f"88283473{i:02d}ff",
                        "centroid_lat": 41.5,
                        "centroid_lon": -71.5 - 0.01 * i,
                        "forecast_issue_time": issue,
                        "forecast_valid_time": issue + pd.Timedelta(hours=int(h)),
                        "forecast_horizon_hours": float(h),
                        "ensemble_member": m,
                        "variable": "temperature_mean_c",
                        "value": 10.0 + rng.standard_normal(),
                        "ensemble_system": "gefs",
                        "quality_flag": "ok" if rng.random() > 0.1 else "stale",
                        "qc_group": "forcing",
                    }
                )
    return pd.DataFrame(rows)


@pytest.mark.integration
class TestForecastFoundationPipeline:
    @pytest.fixture
    def forecast_df(self) -> pd.DataFrame:
        return _silver_forecast_fixture()

    @pytest.fixture
    def historical_state(self, forecast_df: pd.DataFrame) -> pd.DataFrame:
        cells = forecast_df["h3_index_res9"].unique()
        return pd.DataFrame(
            {
                "h3_index_res9": cells,
                "variable": ["temperature_mean_c"] * len(cells),
                "date": [pd.Timestamp("2026-04-24")] * len(cells),
                "value": [11.5, 12.0],
            }
        )

    def test_produces_all_7_tables(
        self, forecast_df: pd.DataFrame, historical_state: pd.DataFrame,
    ) -> None:
        outputs = ForecastFoundationPipeline().run(
            forecast_df, historical_state=historical_state,
        )
        expected = {
            "forecast_forcing_short_term", "forecast_forcing_medium_term",
            "forecast_forcing_long_term", "forecast_horizon_index",
            "forecast_state_initialization", "forecast_ensemble_metadata",
            "forecast_quality_summary",
        }
        assert set(outputs.keys()) == expected

    def test_forcing_tables_partition_by_horizon_bucket(
        self, forecast_df: pd.DataFrame,
    ) -> None:
        outputs = ForecastFoundationPipeline().run(forecast_df)
        # 5 horizons in fixture: 6, 24, 72 (short), 168 (medium), 500 (long).
        n_cells = forecast_df["h3_index_res9"].nunique()
        n_members = forecast_df["ensemble_member"].nunique()
        assert len(outputs["forecast_forcing_short_term"]) == n_cells * n_members * 3
        assert len(outputs["forecast_forcing_medium_term"]) == n_cells * n_members * 1
        assert len(outputs["forecast_forcing_long_term"]) == n_cells * n_members * 1

    def test_forcing_tables_carry_per_row_temporal_fields(
        self, forecast_df: pd.DataFrame,
    ) -> None:
        outputs = ForecastFoundationPipeline().run(forecast_df)
        st = outputs["forecast_forcing_short_term"]
        assert (st["mode"] == "short_term").all()
        # forecast_issue_time and forecast_valid_time are populated (not NaT).
        assert pd.notna(st["forecast_issue_time"]).all()
        assert pd.notna(st["forecast_valid_time"]).all()
        assert (st["forecast_horizon_hours"] <= 72).all()

    def test_horizon_index_one_row_per_bucket(
        self, forecast_df: pd.DataFrame,
    ) -> None:
        outputs = ForecastFoundationPipeline().run(forecast_df)
        idx = outputs["forecast_horizon_index"]
        assert set(idx["horizon_bucket"].unique()) == {"short_term", "medium_term", "long_term"}
        assert (idx["horizon_end"] >= idx["horizon_start"]).all()

    def test_state_initialization_uses_history(
        self, forecast_df: pd.DataFrame, historical_state: pd.DataFrame,
    ) -> None:
        outputs = ForecastFoundationPipeline().run(
            forecast_df, historical_state=historical_state,
        )
        si = outputs["forecast_state_initialization"]
        assert len(si) == 2  # one row per (cell, variable)
        assert (si["init_source"] == "historical").all()
        assert si["initial_value"].isin([11.5, 12.0]).all()

    def test_state_initialization_empty_without_history(
        self, forecast_df: pd.DataFrame,
    ) -> None:
        outputs = ForecastFoundationPipeline().run(forecast_df)
        assert outputs["forecast_state_initialization"].empty

    def test_ensemble_metadata_member_count(self, forecast_df: pd.DataFrame) -> None:
        outputs = ForecastFoundationPipeline().run(forecast_df)
        em = outputs["forecast_ensemble_metadata"]
        assert (em["member_count"] == 5).all()

    def test_quality_summary_has_pass_fraction(
        self, forecast_df: pd.DataFrame,
    ) -> None:
        outputs = ForecastFoundationPipeline().run(forecast_df)
        qs = outputs["forecast_quality_summary"]
        assert (qs["pass_fraction"] >= 0.0).all()
        assert (qs["pass_fraction"] <= 1.0).all()

    def test_canonical_envelope_present(self, forecast_df: pd.DataFrame) -> None:
        outputs = ForecastFoundationPipeline().run(forecast_df)
        for name, df in outputs.items():
            if df.empty:
                continue
            assert (df["canonical_crs"] == "EPSG:4326").all(), name
            assert (df["mode"].isin(VALID_MODES)).all(), name

    def test_horizon_hours_inferred_from_times(
        self, forecast_df: pd.DataFrame,
    ) -> None:
        df = forecast_df.drop(columns=["forecast_horizon_hours"])
        outputs = ForecastFoundationPipeline().run(df)
        # Pipeline should re-compute the horizon hours and bucket correctly.
        assert len(outputs["forecast_forcing_short_term"]) > 0

    def test_missing_required_column_raises(self) -> None:
        bad = pd.DataFrame({"h3_index_res9": ["x"]})
        with pytest.raises(KeyError, match=r"forecast_issue_time|forecast_valid_time"):
            ForecastFoundationPipeline().run(bad)

    def test_empty_input_returns_empty(self) -> None:
        empty = pd.DataFrame(
            columns=[
                "h3_index_res9", "grid_cell_id", "h3_res7", "h3_res8",
                "centroid_lat", "centroid_lon",
                "forecast_issue_time", "forecast_valid_time", "variable", "value",
            ]
        )
        assert ForecastFoundationPipeline().run(empty) == {}

    def test_custom_config_propagates(self, forecast_df: pd.DataFrame) -> None:
        cfg = ForecastFoundationConfig(config_version="42.0-test", short_term_max_hours=48)
        outputs = ForecastFoundationPipeline(cfg).run(forecast_df)
        # Tighter short-term window: only horizons 6 and 24 stay short_term.
        st = outputs["forecast_forcing_short_term"]
        assert (st["forecast_horizon_hours"] <= 48).all()
        for name, df in outputs.items():
            if df.empty:
                continue
            assert (df["config_version"] == "42.0-test").all(), name


def _silver_energy_balance_fixture(
    *, n_cells: int = 3, n_days: int = 14,
) -> pd.DataFrame:
    """Build a daily met-forcing frame with seasonal swing for cell-days."""
    rng = np.random.default_rng(0)
    dates = pd.date_range("2026-01-01", periods=n_days, freq="D")
    rows = []
    for i in range(n_cells):
        for d in dates:
            doy = d.dayofyear
            seasonal = -8.0 + 18.0 * np.sin(2 * np.pi * (doy - 80) / 365)
            rows.append(
                {
                    "h3_index_res9": f"89283473{i:03d}ffffff",
                    "grid_cell_id": f"cell_{i:03d}",
                    "h3_res7": f"872834{i:02d}ff",
                    "h3_res8": f"88283473{i:02d}ff",
                    "centroid_lat": 41.5,
                    "centroid_lon": -71.5 - 0.01 * i,
                    "date": d,
                    "t_min_c": seasonal - 4.0 + rng.standard_normal(),
                    "t_max_c": seasonal + 6.0 + rng.standard_normal(),
                    "sw_in_w_m2": float(np.clip(
                        450.0 + 250.0 * np.sin(2 * np.pi * (doy - 80) / 365)
                        + 60.0 * rng.standard_normal(), 0.0, None,
                    )),
                    "vpd_kpa": float(np.clip(
                        0.6 + 0.4 * np.sin(2 * np.pi * (doy - 80) / 365)
                        + 0.2 * rng.standard_normal(), 0.0, None,
                    )),
                    "wind_mps": float(np.clip(4.0 + 1.5 * rng.standard_normal(), 0.0, None)),
                    "humidity_proxy": 0.6,
                    "saturation": 0.4,
                    "time_of_wetness": 0.5,
                    "solar_exposure": 0.6,
                    "z0_m": 0.05,
                    "land_cover_modifier": 0.0,
                }
            )
    return pd.DataFrame(rows)


@pytest.mark.integration
class TestEnergyBalanceFoundationPipeline:
    @pytest.fixture
    def forcing(self) -> pd.DataFrame:
        return _silver_energy_balance_fixture(n_cells=3, n_days=14)

    def test_produces_all_9_tables(self, forcing: pd.DataFrame) -> None:
        outputs = EnergyBalanceFoundationPipeline().run(forcing)
        expected = {
            "grid_daily_energy_surface_temperature_proxy",
            "grid_daily_energy_net_radiation_proxy",
            "grid_daily_energy_solar_warming_support",
            "grid_daily_energy_melt_support",
            "grid_daily_energy_thaw_support",
            "grid_daily_energy_drying_energy_support",
            "grid_daily_energy_evaporative_demand",
            "grid_daily_energy_reference_et_proxy",
            "grid_daily_energy_freeze_thaw_transition",
        }
        assert set(outputs.keys()) == expected

    def test_row_count_matches_forcing(self, forcing: pd.DataFrame) -> None:
        outputs = EnergyBalanceFoundationPipeline().run(forcing)
        for name, df in outputs.items():
            assert len(df) == len(forcing), name

    def test_bounded_supports_in_unit_interval(self, forcing: pd.DataFrame) -> None:
        outputs = EnergyBalanceFoundationPipeline().run(forcing)
        for table, col in [
            ("grid_daily_energy_solar_warming_support", "solar_warming"),
            ("grid_daily_energy_melt_support", "melt_support"),
            ("grid_daily_energy_thaw_support", "thaw_support"),
            ("grid_daily_energy_drying_energy_support", "drying_energy"),
            ("grid_daily_energy_freeze_thaw_transition", "ft_transition_support"),
        ]:
            v = outputs[table][col].to_numpy()
            assert np.all(v >= 0.0) and np.all(v <= 1.0), f"{table}.{col}"

    def test_canonical_envelope_present(self, forcing: pd.DataFrame) -> None:
        outputs = EnergyBalanceFoundationPipeline().run(forcing)
        for name, df in outputs.items():
            assert (df["canonical_crs"] == "EPSG:4326").all(), name
            assert (df["mode"].isin(VALID_MODES)).all(), name

    def test_warming_rate_is_per_cell(self, forcing: pd.DataFrame) -> None:
        outputs = EnergyBalanceFoundationPipeline().run(forcing)
        thaw = outputs["grid_daily_energy_thaw_support"]
        # First row of each cell should have warming_rate=0.
        first_per_cell = thaw.groupby("hex_id").head(1)
        assert (first_per_cell["warming_rate_c_per_day"] == 0.0).all()

    def test_missing_required_column_raises(self) -> None:
        bad = pd.DataFrame({"h3_index_res9": ["x"]})
        with pytest.raises(KeyError, match="t_min_c|t_max_c"):
            EnergyBalanceFoundationPipeline().run(bad)

    def test_empty_returns_empty(self) -> None:
        empty = pd.DataFrame(columns=[
            "h3_index_res9", "grid_cell_id", "h3_res7", "h3_res8",
            "centroid_lat", "centroid_lon", "date",
            "t_min_c", "t_max_c", "sw_in_w_m2", "vpd_kpa", "wind_mps",
        ])
        assert EnergyBalanceFoundationPipeline().run(empty) == {}

    def test_custom_config_propagates(self, forcing: pd.DataFrame) -> None:
        cfg = EnergyBalanceFoundationConfig(config_version="42.0-test", melt_temp_scale_c=1.0)
        outputs = EnergyBalanceFoundationPipeline(cfg).run(forcing)
        for name, df in outputs.items():
            assert (df["config_version"] == "42.0-test").all(), name
        # Tighter melt temp scale should produce more saturation at melt.
        v_strict = outputs["grid_daily_energy_melt_support"]["melt_support"].to_numpy()
        v_default = (
            EnergyBalanceFoundationPipeline()
            .run(forcing)["grid_daily_energy_melt_support"]["melt_support"]
            .to_numpy()
        )
        assert v_strict.mean() >= v_default.mean()

    def test_hargreaves_method(self, forcing: pd.DataFrame) -> None:
        cfg = EnergyBalanceFoundationConfig(et0_method="hargreaves")
        outputs = EnergyBalanceFoundationPipeline(cfg).run(forcing)
        et0 = outputs["grid_daily_energy_reference_et_proxy"]
        # Hargreaves can be 0 in winter; verify column exists and method code is 1.
        assert "et0_mm_day" in et0.columns
        assert (et0["et0_method"] == 1.0).all()


def _silver_moisture_fixture(*, n_cells: int = 3, n_days: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    dates = pd.date_range("2026-01-01", periods=n_days, freq="D")
    rows = []
    for i in range(n_cells):
        for d in dates:
            rh = float(np.clip(60.0 + 25.0 * rng.random(), 0.0, 100.0))
            rows.append({
                "h3_index_res9": f"89283473{i:03d}ffffff",
                "grid_cell_id": f"cell_{i:03d}",
                "h3_res7": f"872834{i:02d}ff",
                "h3_res8": f"88283473{i:02d}ff",
                "centroid_lat": 41.5,
                "centroid_lon": -71.5 - 0.01 * i,
                "date": d,
                "rh_pct": rh,
                "precip_mm": float(max(0.0, rng.standard_normal() + 0.5)),
                "t_air_c": float(5.0 + 8.0 * rng.standard_normal()),
                "wind_mps": float(max(0.0, 4.0 + 1.5 * rng.standard_normal())),
                "sw_in_w_m2": float(max(0.0, 300.0 + 100.0 * rng.standard_normal())),
                "vpd_kpa": float(max(0.0, 0.5 + 0.3 * rng.standard_normal())),
                "t_surface_c": float(5.0 + 9.0 * rng.standard_normal()),
                "canopy_fraction": float(np.clip(0.3 + 0.2 * rng.standard_normal(), 0.0, 1.0)),
            })
    return pd.DataFrame(rows)


@pytest.mark.integration
class TestMoistureFoundationPipeline:
    @pytest.fixture
    def forcing(self) -> pd.DataFrame:
        return _silver_moisture_fixture(n_cells=3, n_days=30)

    def test_produces_all_7_tables(self, forcing: pd.DataFrame) -> None:
        from hazard_platform.foundation.moisture import MoistureFoundationPipeline
        outputs = MoistureFoundationPipeline().run(forcing)
        expected = {
            "grid_daily_moisture_wetness_indicator",
            "grid_daily_moisture_time_of_wetness",
            "grid_daily_moisture_wet_dry_cycles",
            "grid_daily_moisture_humidity_persistence",
            "grid_daily_moisture_condensation_favorability",
            "grid_daily_moisture_surface_retention",
            "grid_daily_moisture_drying_rate_proxy",
        }
        assert set(outputs.keys()) == expected

    def test_wide_tables_have_one_row_per_observation(self, forcing: pd.DataFrame) -> None:
        from hazard_platform.foundation.moisture import MoistureFoundationPipeline
        outputs = MoistureFoundationPipeline().run(forcing)
        for name in [
            "grid_daily_moisture_wetness_indicator",
            "grid_daily_moisture_condensation_favorability",
            "grid_daily_moisture_surface_retention",
            "grid_daily_moisture_drying_rate_proxy",
        ]:
            assert len(outputs[name]) == len(forcing), name

    def test_long_tables_have_one_row_per_obs_per_window(
        self, forcing: pd.DataFrame,
    ) -> None:
        from hazard_platform.foundation.moisture import (
            MoistureFoundationConfig,
            MoistureFoundationPipeline,
        )
        cfg = MoistureFoundationConfig()
        outputs = MoistureFoundationPipeline(cfg).run(forcing)
        assert len(outputs["grid_daily_moisture_time_of_wetness"]) == (
            len(forcing) * len(cfg.tow_window_days)
        )
        assert len(outputs["grid_daily_moisture_wet_dry_cycles"]) == (
            len(forcing) * len(cfg.wd_cycle_window_days)
        )
        assert len(outputs["grid_daily_moisture_humidity_persistence"]) == (
            len(forcing) * len(cfg.humidity_persistence_window_days)
        )

    def test_tow_in_unit_interval(self, forcing: pd.DataFrame) -> None:
        from hazard_platform.foundation.moisture import MoistureFoundationPipeline
        outputs = MoistureFoundationPipeline().run(forcing)
        tow = outputs["grid_daily_moisture_time_of_wetness"]["tow_fraction"]
        assert (tow >= 0.0).all() and (tow <= 1.0).all()

    def test_canonical_envelope_present(self, forcing: pd.DataFrame) -> None:
        from hazard_platform.foundation.moisture import MoistureFoundationPipeline
        outputs = MoistureFoundationPipeline().run(forcing)
        for name, df in outputs.items():
            assert (df["canonical_crs"] == "EPSG:4326").all(), name
            assert (df["mode"].isin(VALID_MODES)).all(), name

    def test_missing_required_column_raises(self) -> None:
        from hazard_platform.foundation.moisture import MoistureFoundationPipeline
        bad = pd.DataFrame({"h3_index_res9": ["x"]})
        with pytest.raises(KeyError, match="rh_pct|precip_mm"):
            MoistureFoundationPipeline().run(bad)

    def test_empty_returns_empty(self) -> None:
        from hazard_platform.foundation.moisture import MoistureFoundationPipeline
        empty = pd.DataFrame(columns=[
            "h3_index_res9", "grid_cell_id", "h3_res7", "h3_res8",
            "centroid_lat", "centroid_lon", "date", "rh_pct", "precip_mm",
        ])
        assert MoistureFoundationPipeline().run(empty) == {}

    def test_custom_threshold_changes_wetness_count(
        self, forcing: pd.DataFrame,
    ) -> None:
        from hazard_platform.foundation.moisture import (
            MoistureFoundationConfig,
            MoistureFoundationPipeline,
        )
        loose = MoistureFoundationConfig(rh_wet_threshold_pct=50.0)
        strict = MoistureFoundationConfig(rh_wet_threshold_pct=99.0)
        out_loose = MoistureFoundationPipeline(loose).run(forcing)
        out_strict = MoistureFoundationPipeline(strict).run(forcing)
        assert (
            out_loose["grid_daily_moisture_wetness_indicator"]["w_flag"].sum()
            >= out_strict["grid_daily_moisture_wetness_indicator"]["w_flag"].sum()
        )


def _silver_phase_fixture(*, n_cells: int = 3, n_days: int = 14) -> pd.DataFrame:
    """Mixed-season fixture for phase partitioning integration."""
    rng = np.random.default_rng(0)
    dates = pd.date_range("2026-01-15", periods=n_days, freq="D")  # mid-winter
    rows = []
    for i in range(n_cells):
        for d in dates:
            t_min = float(-5.0 + 4.0 * rng.standard_normal())
            t_max = float(t_min + 6.0 + abs(rng.standard_normal()))
            rows.append({
                "h3_index_res9": f"89283473{i:03d}ffffff",
                "grid_cell_id": f"cell_{i:03d}",
                "h3_res7": f"872834{i:02d}ff",
                "h3_res8": f"88283473{i:02d}ff",
                "centroid_lat": 41.5,
                "centroid_lon": -71.5 - 0.01 * i,
                "date": d,
                "t_min_c": t_min,
                "t_max_c": t_max,
                "rh_pct": float(np.clip(80.0 + 10.0 * rng.standard_normal(), 0.0, 100.0)),
                "precip_mm": float(max(0.0, rng.exponential(2.0))),
                "t_surface_c": float(0.5 * (t_min + t_max) - 1.0),
                "surface_retention": 0.6,
                "wetness_support": 0.7,
                "antecedent_snow_state": float(np.clip(rng.random(), 0.0, 1.0)),
            })
    return pd.DataFrame(rows)


@pytest.mark.integration
class TestPhaseFoundationPipeline:
    @pytest.fixture
    def forcing(self) -> pd.DataFrame:
        return _silver_phase_fixture()

    def test_produces_all_9_tables(self, forcing: pd.DataFrame) -> None:
        from hazard_platform.foundation.phase import PhaseFoundationPipeline
        outputs = PhaseFoundationPipeline().run(forcing)
        expected = {
            "grid_daily_phase_liquid_fraction",
            "grid_daily_phase_snow_fraction",
            "grid_daily_phase_freezing_rain_support",
            "grid_daily_phase_wet_snow_support",
            "grid_daily_phase_mixed_precip_support",
            "grid_daily_phase_rain_on_snow_support",
            "grid_daily_phase_near_freezing_precipitation",
            "grid_daily_phase_liquid_equivalent_precipitation",
            "grid_daily_phase_snow_water_equivalent_proxy",
        }
        assert set(outputs.keys()) == expected

    def test_row_count_matches_forcing(self, forcing: pd.DataFrame) -> None:
        from hazard_platform.foundation.phase import PhaseFoundationPipeline
        outputs = PhaseFoundationPipeline().run(forcing)
        for name, df in outputs.items():
            assert len(df) == len(forcing), name

    def test_phase_fractions_sum_to_one(self, forcing: pd.DataFrame) -> None:
        from hazard_platform.foundation.phase import PhaseFoundationPipeline
        outputs = PhaseFoundationPipeline().run(forcing)
        f_liq = outputs["grid_daily_phase_liquid_fraction"]["f_liq"].to_numpy()
        f_snow = outputs["grid_daily_phase_snow_fraction"]["f_snow"].to_numpy()
        assert np.allclose(f_liq + f_snow, 1.0)

    def test_p_liq_plus_swe_equals_precip(self, forcing: pd.DataFrame) -> None:
        from hazard_platform.foundation.phase import PhaseFoundationPipeline
        outputs = PhaseFoundationPipeline().run(forcing)
        p_liq = outputs["grid_daily_phase_liquid_equivalent_precipitation"]["p_liquid_mm"].to_numpy()
        swe = outputs["grid_daily_phase_snow_water_equivalent_proxy"]["swe_proxy_mm"].to_numpy()
        precip = forcing["precip_mm"].to_numpy()
        assert np.allclose(p_liq + swe, precip, atol=1e-6)

    def test_supports_in_unit_interval(self, forcing: pd.DataFrame) -> None:
        from hazard_platform.foundation.phase import PhaseFoundationPipeline
        outputs = PhaseFoundationPipeline().run(forcing)
        for table, col in [
            ("grid_daily_phase_liquid_fraction", "f_liq"),
            ("grid_daily_phase_snow_fraction", "f_snow"),
            ("grid_daily_phase_freezing_rain_support", "fr_support"),
            ("grid_daily_phase_wet_snow_support", "ws_support"),
            ("grid_daily_phase_rain_on_snow_support", "ros_support"),
        ]:
            v = outputs[table][col].to_numpy()
            assert np.all((v >= 0.0) & (v <= 1.0)), f"{table}.{col}"

    def test_canonical_envelope_present(self, forcing: pd.DataFrame) -> None:
        from hazard_platform.foundation.phase import PhaseFoundationPipeline
        outputs = PhaseFoundationPipeline().run(forcing)
        for name, df in outputs.items():
            assert (df["canonical_crs"] == "EPSG:4326").all(), name
            assert (df["mode"].isin(VALID_MODES)).all(), name

    def test_missing_required_column_raises(self) -> None:
        from hazard_platform.foundation.phase import PhaseFoundationPipeline
        bad = pd.DataFrame({"h3_index_res9": ["x"]})
        with pytest.raises(KeyError, match="t_min_c|t_max_c|rh_pct|precip_mm"):
            PhaseFoundationPipeline().run(bad)

    def test_empty_returns_empty(self) -> None:
        from hazard_platform.foundation.phase import PhaseFoundationPipeline
        empty = pd.DataFrame(columns=[
            "h3_index_res9", "grid_cell_id", "h3_res7", "h3_res8",
            "centroid_lat", "centroid_lon", "date",
            "t_min_c", "t_max_c", "rh_pct", "precip_mm",
        ])
        assert PhaseFoundationPipeline().run(empty) == {}


def _silver_hydrology_fixture(*, n_cells: int = 3, n_days: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    dates = pd.date_range("2026-04-01", periods=n_days, freq="D")
    rows = []
    hsg_pool = np.array(["A", "B", "C", "D"])
    for i in range(n_cells):
        cell_hsg = str(hsg_pool[i % len(hsg_pool)])
        for d in dates:
            rows.append({
                "h3_index_res9": f"89283473{i:03d}ffffff",
                "grid_cell_id": f"cell_{i:03d}",
                "h3_res7": f"872834{i:02d}ff",
                "h3_res8": f"88283473{i:02d}ff",
                "centroid_lat": 41.5,
                "centroid_lon": -71.5 - 0.01 * i,
                "date": d,
                "precip_mm": float(max(0.0, rng.exponential(2.0))),
                "et0_mm_day": float(max(0.0, 3.0 + rng.standard_normal())),
                "awc_mm": 200.0,
                "hsg": cell_hsg,
                "slope_deg": 5.0,
                "twi": 8.0,
                "flow_accumulation": 5.0,
            })
    return pd.DataFrame(rows)


@pytest.mark.integration
class TestHydrologyFoundationPipeline:
    @pytest.fixture
    def forcing(self) -> pd.DataFrame:
        return _silver_hydrology_fixture(n_cells=3, n_days=60)

    def test_produces_all_13_tables(self, forcing: pd.DataFrame) -> None:
        from hazard_platform.foundation.hydrology import HydrologyFoundationPipeline
        outputs = HydrologyFoundationPipeline().run(forcing)
        expected = {
            "grid_daily_hydro_effective_precipitation",
            "grid_daily_hydro_infiltration_capacity",
            "grid_daily_hydro_actual_infiltration",
            "grid_daily_hydro_surface_runoff",
            "grid_daily_hydro_drainage",
            "grid_daily_hydro_soil_storage",
            "grid_daily_hydro_soil_saturation",
            "grid_daily_hydro_flow_concentration",
            "grid_daily_hydro_ponding",
            "grid_daily_hydro_shallow_groundwater_proxy",
            "grid_daily_hydro_wetness_persistence",
            "grid_daily_hydro_antecedent_precipitation",
            "grid_daily_hydro_climatic_water_deficit",
        }
        assert set(outputs.keys()) == expected

    def test_storage_bounded_by_capacity(self, forcing: pd.DataFrame) -> None:
        from hazard_platform.foundation.hydrology import HydrologyFoundationPipeline
        outputs = HydrologyFoundationPipeline().run(forcing)
        st = outputs["grid_daily_hydro_soil_storage"]
        assert (st["storage_mm"] >= 0.0).all()
        assert (st["storage_mm"] <= st["capacity_mm"]).all()

    def test_saturation_in_unit_interval(self, forcing: pd.DataFrame) -> None:
        from hazard_platform.foundation.hydrology import HydrologyFoundationPipeline
        outputs = HydrologyFoundationPipeline().run(forcing)
        sat = outputs["grid_daily_hydro_soil_saturation"]["saturation"]
        assert (sat >= 0.0).all() and (sat <= 1.0).all()

    def test_water_balance_per_step(self, forcing: pd.DataFrame) -> None:
        """Per-cell-day, P = R + I + (P_eff - I)_overflow.

        With capacity-limited infiltration, P_eff that exceeds I goes to
        nothing in this simple model — but R + min(P_eff, I_cap, room) ==
        P - max(P_eff - I_cap_or_room, 0). Verify R + I <= P.
        """
        from hazard_platform.foundation.hydrology import HydrologyFoundationPipeline
        outputs = HydrologyFoundationPipeline().run(forcing)
        r = outputs["grid_daily_hydro_surface_runoff"]["r_mm"].to_numpy()
        i = outputs["grid_daily_hydro_actual_infiltration"]["i_mm"].to_numpy()
        p = forcing["precip_mm"].to_numpy()
        assert np.all(r + i <= p + 1e-9)

    def test_long_tables_have_per_window_rows(self, forcing: pd.DataFrame) -> None:
        from hazard_platform.foundation.hydrology import (
            HydrologyFoundationConfig, HydrologyFoundationPipeline,
        )
        cfg = HydrologyFoundationConfig()
        outputs = HydrologyFoundationPipeline(cfg).run(forcing)
        assert len(outputs["grid_daily_hydro_wetness_persistence"]) == (
            len(forcing) * len(cfg.wetness_persistence_window_days)
        )
        assert len(outputs["grid_daily_hydro_antecedent_precipitation"]) == (
            len(forcing) * len(cfg.antecedent_precipitation_window_days)
        )

    def test_canonical_envelope_present(self, forcing: pd.DataFrame) -> None:
        from hazard_platform.foundation.hydrology import HydrologyFoundationPipeline
        outputs = HydrologyFoundationPipeline().run(forcing)
        for name, df in outputs.items():
            assert (df["canonical_crs"] == "EPSG:4326").all(), name
            assert (df["mode"].isin(VALID_MODES)).all(), name

    def test_drier_hsg_more_runoff(self) -> None:
        """HSG D (clayey, low infiltration) should produce more runoff than A."""
        from hazard_platform.foundation.hydrology import HydrologyFoundationPipeline
        rng = np.random.default_rng(0)
        dates = pd.date_range("2026-04-01", periods=14, freq="D")
        base = lambda hsg, hex_id: pd.DataFrame([
            {
                "h3_index_res9": hex_id, "grid_cell_id": "c",
                "h3_res7": "x", "h3_res8": "y",
                "centroid_lat": 41.5, "centroid_lon": -71.5,
                "date": d, "precip_mm": 10.0, "et0_mm_day": 3.0,
                "awc_mm": 200.0, "hsg": hsg,
                "slope_deg": 5.0, "twi": 8.0, "flow_accumulation": 5.0,
            } for d in dates
        ])
        a = HydrologyFoundationPipeline().run(base("A", "8928347a000ffffff"))
        d = HydrologyFoundationPipeline().run(base("D", "8928347d000ffffff"))
        assert (
            d["grid_daily_hydro_surface_runoff"]["r_mm"].sum()
            > a["grid_daily_hydro_surface_runoff"]["r_mm"].sum()
        )

    def test_missing_required_column_raises(self) -> None:
        from hazard_platform.foundation.hydrology import HydrologyFoundationPipeline
        bad = pd.DataFrame({"h3_index_res9": ["x"]})
        with pytest.raises(KeyError, match="precip_mm|et0_mm_day|awc_mm"):
            HydrologyFoundationPipeline().run(bad)

    def test_empty_returns_empty(self) -> None:
        from hazard_platform.foundation.hydrology import HydrologyFoundationPipeline
        empty = pd.DataFrame(columns=[
            "h3_index_res9", "grid_cell_id", "h3_res7", "h3_res8",
            "centroid_lat", "centroid_lon", "date", "precip_mm", "et0_mm_day",
            "awc_mm", "hsg", "slope_deg", "twi", "flow_accumulation",
        ])
        assert HydrologyFoundationPipeline().run(empty) == {}


def _silver_soil_state_fixture(*, n_cells: int = 3, n_days: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    dates = pd.date_range("2026-01-01", periods=n_days, freq="D")
    rows = []
    drainage_pool = ["well", "moderately_well", "poorly", "very_poorly"]
    for i in range(n_cells):
        for d in dates:
            doy = d.dayofyear
            seasonal_t = -8.0 + 16.0 * np.sin(2 * np.pi * (doy - 80) / 365)
            rows.append({
                "h3_index_res9": f"89283473{i:03d}ffffff",
                "grid_cell_id": f"cell_{i:03d}",
                "h3_res7": f"872834{i:02d}ff",
                "h3_res8": f"88283473{i:02d}ff",
                "centroid_lat": 41.5,
                "centroid_lon": -71.5 - 0.01 * i,
                "date": d,
                "awc_mm": 200.0,
                "drainage_class": drainage_pool[i % len(drainage_pool)],
                "permeability_mm_h": 5.0 + 5.0 * float(rng.random()),
                "restrictive_depth_cm": 60.0,
                "clay_fraction": 0.10 + 0.20 * (i % 4) / 3.0,
                "silt_fraction": 0.40,
                "saturation": float(np.clip(0.45 + 0.2 * rng.standard_normal(), 0.0, 1.0)),
                "soil_temp_c": float(seasonal_t + 0.5 * rng.standard_normal()),
                "gw_proxy": float(np.clip(0.5 + 0.1 * rng.standard_normal(), 0.0, 1.0)),
                "ponding_mm": float(max(0.0, rng.exponential(1.0))),
            })
    return pd.DataFrame(rows)


@pytest.mark.integration
class TestSoilStateFoundationPipeline:
    @pytest.fixture
    def forcing(self) -> pd.DataFrame:
        return _silver_soil_state_fixture()

    def test_produces_all_9_tables(self, forcing: pd.DataFrame) -> None:
        from hazard_platform.foundation.soil_state import SoilStateFoundationPipeline
        outputs = SoilStateFoundationPipeline().run(forcing)
        expected = {
            "grid_static_soil_storage_capacity",
            "grid_static_soil_drainage_limitation",
            "grid_static_soil_restrictive_layer_support",
            "grid_static_soil_shrink_swell_support",
            "grid_static_soil_frost_susceptibility",
            "grid_daily_soil_frozen_state_support",
            "grid_daily_soil_moisture_cycle_amplitude",
            "grid_daily_soil_foundation_instability_support",
            "grid_daily_soil_underground_moisture_exposure",
        }
        assert set(outputs.keys()) == expected

    def test_static_tables_one_row_per_cell(self, forcing: pd.DataFrame) -> None:
        from hazard_platform.foundation.soil_state import SoilStateFoundationPipeline
        outputs = SoilStateFoundationPipeline().run(forcing)
        n_cells = forcing["h3_index_res9"].nunique()
        for name in [
            "grid_static_soil_storage_capacity",
            "grid_static_soil_drainage_limitation",
            "grid_static_soil_restrictive_layer_support",
            "grid_static_soil_shrink_swell_support",
            "grid_static_soil_frost_susceptibility",
        ]:
            assert len(outputs[name]) == n_cells, name

    def test_daily_tables_one_row_per_observation(self, forcing: pd.DataFrame) -> None:
        from hazard_platform.foundation.soil_state import SoilStateFoundationPipeline
        outputs = SoilStateFoundationPipeline().run(forcing)
        for name in [
            "grid_daily_soil_frozen_state_support",
            "grid_daily_soil_moisture_cycle_amplitude",
            "grid_daily_soil_foundation_instability_support",
            "grid_daily_soil_underground_moisture_exposure",
        ]:
            assert len(outputs[name]) == len(forcing), name

    def test_supports_in_unit_interval(self, forcing: pd.DataFrame) -> None:
        from hazard_platform.foundation.soil_state import SoilStateFoundationPipeline
        outputs = SoilStateFoundationPipeline().run(forcing)
        for table, col in [
            ("grid_static_soil_drainage_limitation", "dl"),
            ("grid_static_soil_restrictive_layer_support", "rl_support"),
            ("grid_static_soil_shrink_swell_support", "ss_support"),
            ("grid_static_soil_frost_susceptibility", "fs_support"),
            ("grid_daily_soil_frozen_state_support", "fz_support"),
            ("grid_daily_soil_foundation_instability_support", "fi_support"),
            ("grid_daily_soil_underground_moisture_exposure", "ume"),
        ]:
            v = outputs[table][col].to_numpy()
            assert np.all((v >= 0.0) & (v <= 1.0)), f"{table}.{col}"

    def test_canonical_envelope_present(self, forcing: pd.DataFrame) -> None:
        from hazard_platform.foundation.soil_state import SoilStateFoundationPipeline
        outputs = SoilStateFoundationPipeline().run(forcing)
        for name, df in outputs.items():
            assert (df["canonical_crs"] == "EPSG:4326").all(), name
            assert (df["mode"].isin(VALID_MODES)).all(), name

    def test_winter_more_frozen_than_summer(self, forcing: pd.DataFrame) -> None:
        from hazard_platform.foundation.soil_state import SoilStateFoundationPipeline
        outputs = SoilStateFoundationPipeline().run(forcing)
        fz = outputs["grid_daily_soil_frozen_state_support"]
        # Forcing is Jan-Mar; winter days should have notable frozen support
        # while late-spring days should not.
        early = fz[pd.to_datetime(fz["date"]) < pd.Timestamp("2026-02-01")]["fz_support"]
        late = fz[pd.to_datetime(fz["date"]) > pd.Timestamp("2026-02-15")]["fz_support"]
        assert early.mean() >= late.mean()

    def test_missing_required_column_raises(self) -> None:
        from hazard_platform.foundation.soil_state import SoilStateFoundationPipeline
        bad = pd.DataFrame({"h3_index_res9": ["x"]})
        with pytest.raises(KeyError, match="awc_mm|saturation|soil_temp_c"):
            SoilStateFoundationPipeline().run(bad)

    def test_empty_returns_empty(self) -> None:
        from hazard_platform.foundation.soil_state import SoilStateFoundationPipeline
        empty = pd.DataFrame(columns=[
            "h3_index_res9", "grid_cell_id", "h3_res7", "h3_res8",
            "centroid_lat", "centroid_lon", "date",
            "awc_mm", "drainage_class", "permeability_mm_h", "restrictive_depth_cm",
            "clay_fraction", "silt_fraction",
            "saturation", "soil_temp_c", "gw_proxy", "ponding_mm",
        ])
        assert SoilStateFoundationPipeline().run(empty) == {}
