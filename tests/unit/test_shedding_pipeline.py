"""Tests for the shedding support pipeline orchestrator and validation."""

from __future__ import annotations

import datetime

import pandas as pd
import pytest

from hazard_platform.features.snow_shedding_support.config import (
    SheddingSupportConfig,
)
from hazard_platform.features.snow_shedding_support.shedding_support_builder import (
    SheddingSupportPipeline, TABLE_NAME_MAP,
)
from hazard_platform.features.snow_shedding_support.shedding_validation import (
    reports_to_qa_frame, run_shedding_validation,
)


# ── Fixtures ────────────────────────────────────────────────────────────────


@pytest.fixture
def domain_config():
    from hazard_platform.config.models import (
        BoundingBox, CoastMockConfig, DomainConfig, LandcoverMockConfig,
        MarineMockConfig, MockConfig, SoilsMockConfig, TerrainMockConfig,
    )
    return DomainConfig(
        name="rhode_island", state_fips="44",
        bounding_box=BoundingBox(min_lon=-71.9, max_lon=-71.1,
                                 min_lat=41.1, max_lat=42.0),
        mock=MockConfig(seed=42,
            terrain=TerrainMockConfig(elevation_range_m=(0, 250),
                                       mean_elevation_m=60),
            soils=SoilsMockConfig(dominant_textures=["loam"],
                                   drainage_classes=["well_drained"]),
            landcover=LandcoverMockConfig(nlcd_classes=[11, 21, 41]),
            coast=CoastMockConfig(max_distance_km=60),
            marine=MarineMockConfig(wave_height_range_m=(0, 3),
                                     surge_height_range_m=(0, 2)),
        ),
    )


@pytest.fixture
def small_grid():
    # Must include grid_cell_id + h3_res7/8 because downstream QA checks rely
    # on them, but the mock generators only consume h3_index_res9 + centroids.
    return pd.DataFrame({
        "h3_index_res9": ["892a100d003ffff", "892a100d007ffff"],
        "grid_cell_id":  ["g4k_385_1288",     "g4k_386_1289"],
        "h3_res7":       ["892a100ffff",      "892a100ffff"],
        "h3_res8":       ["892a100d0ffff",    "892a100d0ffff"],
        "centroid_lat":  [41.7, 41.75],
        "centroid_lon":  [-71.4, -71.3],
    })


@pytest.fixture
def tables(domain_config, small_grid):
    """Run the pipeline once for a short window and reuse across tests."""
    cfg = SheddingSupportConfig()
    pipe = SheddingSupportPipeline(domain_config, cfg)
    return pipe.run(
        small_grid, datetime.date(2020, 1, 1), datetime.date(2020, 1, 10),
    )


# ═══════════════════════════════════════════════════════════════════════════
# Pipeline
# ═══════════════════════════════════════════════════════════════════════════


class TestSheddingPipeline:
    def test_produces_all_required_tables(self, tables):
        required = {
            "min_temperature_harmonized", "max_temperature_harmonized",
            "mean_temperature_harmonized", "radiation_harmonized",
            "wind_speed_harmonized", "wind_direction_harmonized",
            "gust_factor_support", "humidity_support",
            "antecedent_snow_load_support", "radial_snow_baseline_support",
            "snow_density_support",
            "temperature_transition_support",
            "above_freezing_transition_support",
            "freezing_exit_support", "surface_warming_support",
            "solar_release_support", "shedding_wind_support",
            "snow_wetness_retention_support",
            "shedding_temperature_trigger_support",
            "shedding_radiation_trigger_support",
            "shedding_wind_trigger_support",
            "load_instability_support", "retention_loss_support",
            "shedding_favorability_baseline_support",
            "shedding_climatology", "shedding_percentiles",
            "shedding_threshold_support", "transition_event_baseline_support",
            "forecast_temperature", "forecast_radiation",
            "forecast_humidity", "forecast_wind",
        }
        assert required.issubset(set(tables.keys()))

    def test_all_non_forecast_tables_nonempty(self, tables):
        # Forecast tables may be empty if sample_fraction yields zero rows
        # from a 10-day window. Exempt them.
        forecast_keys = {"forecast_temperature", "forecast_radiation",
                         "forecast_humidity", "forecast_wind"}
        for name, df in tables.items():
            if name in forecast_keys:
                continue
            assert len(df) > 0, f"{name} is empty"

    def test_trigger_supports_bounded(self, tables):
        for t in ("shedding_temperature_trigger_support",
                  "shedding_radiation_trigger_support",
                  "shedding_wind_trigger_support"):
            col = t.replace("shedding_", "").replace("_support", "_support")
            # each trigger column has the form <x>_trigger_support
            col = {
                "shedding_temperature_trigger_support": "temperature_trigger_support",
                "shedding_radiation_trigger_support": "radiation_trigger_support",
                "shedding_wind_trigger_support": "wind_trigger_support",
            }[t]
            v = tables[t][col]
            assert (v >= 0).all() and (v <= 1).all(), f"{t} not in [0,1]"

    def test_baseline_bounded(self, tables):
        v = tables["shedding_favorability_baseline_support"][
            "shedding_favorability_baseline"]
        assert (v >= 0).all() and (v <= 1).all()

    def test_load_instability_bounded(self, tables):
        v = tables["load_instability_support"]["load_instability_support"]
        assert (v >= 0).all() and (v <= 1).all()

    def test_retention_loss_bounded(self, tables):
        v = tables["retention_loss_support"]["retention_loss_support"]
        assert (v >= 0).all() and (v <= 1).all()

    def test_climatology_has_monthly_rows(self, tables):
        clim = tables["shedding_climatology"]
        assert "period_type" in clim.columns
        assert (clim["period_type"] == "monthly").all()

    def test_threshold_table_regimes(self, tables):
        thr = tables["shedding_threshold_support"]
        assert set(thr["exposure_regime"]) >= {"low", "moderate", "high", "severe"}

    def test_every_output_is_mappable(self, tables):
        # Every logical name should either be in the name map or be a
        # forecast / threshold / baseline table documented as derivative.
        extra_mapped = {"shedding_threshold_support"}
        missing = (set(tables.keys()) - set(TABLE_NAME_MAP.keys())
                   - extra_mapped)
        # threshold is in the map; forecasts are in the map
        assert not (missing - {"shedding_threshold_support"}), \
            f"unmapped: {missing}"


# ═══════════════════════════════════════════════════════════════════════════
# Consumption of an upstream wet snow hazard baseline
# ═══════════════════════════════════════════════════════════════════════════


class TestWetSnowHazardConsumption:
    def test_upstream_baseline_overrides_mock(self, domain_config, small_grid):
        cfg = SheddingSupportConfig()
        pipe = SheddingSupportPipeline(domain_config, cfg)
        dates = pd.date_range("2020-01-01", periods=5, freq="D")
        wet_snow = pd.DataFrame([
            {"h3_index_res9": cell, "date": d.date(), "snow_baseline": 0.77}
            for cell in small_grid["h3_index_res9"]
            for d in dates
        ])
        out = pipe.run(small_grid, datetime.date(2020, 1, 1),
                       datetime.date(2020, 1, 5), wet_snow_hazard=wet_snow)
        assert (out["radial_snow_baseline_support"]["radial_snow_baseline"]
                == 0.77).all()


# ═══════════════════════════════════════════════════════════════════════════
# Validation
# ═══════════════════════════════════════════════════════════════════════════


class TestSheddingValidation:
    def test_all_groups_produce_reports(self, tables):
        grouped = run_shedding_validation(tables)
        for g in ("shedding", "transition", "snow_release"):
            assert g in grouped
            assert len(grouped[g]) > 0, f"no reports for {g}"

    def test_every_check_passes(self, tables):
        grouped = run_shedding_validation(tables)
        for group_name, reports in grouped.items():
            for rep in reports:
                assert rep.passed, f"{group_name}/{rep.table_name} failed: {rep.summary}"

    def test_qa_frame_has_expected_columns(self, tables):
        grouped = run_shedding_validation(tables)
        frame = reports_to_qa_frame(grouped["shedding"])
        for col in ("table_name", "check_name", "passed",
                     "message", "row_count", "run_timestamp"):
            assert col in frame.columns


# ═══════════════════════════════════════════════════════════════════════════
# Mock realism
# ═══════════════════════════════════════════════════════════════════════════


class TestMockRealism:
    def test_temperature_ordering(self, tables):
        merged = (
            tables["min_temperature_harmonized"]
            .merge(tables["max_temperature_harmonized"],
                   on=["h3_index_res9", "date"])
        )
        assert (merged["temperature_min_c"] <= merged["temperature_max_c"]).all()

    def test_wind_nonneg(self, tables):
        assert (tables["wind_speed_harmonized"]["wind_speed_mps"] >= 0).all()

    def test_humidity_bounds(self, tables):
        hum = tables["humidity_support"]
        for col in ("relative_humidity_mean_pct",
                     "relative_humidity_min_pct",
                     "relative_humidity_max_pct"):
            assert (hum[col] >= 0).all() and (hum[col] <= 100).all()

    def test_antecedent_load_nonneg(self, tables):
        v = tables["antecedent_snow_load_support"]["antecedent_snow_load_kg_m2"]
        assert (v >= 0).all()
