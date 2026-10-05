"""Tests for the dynamic-release precursor pipeline orchestrator."""

from __future__ import annotations

import datetime

import pandas as pd
import pytest

from hazard_platform.features.dynamic_release_support.config import (
    DynamicReleaseSupportConfig,
)
from hazard_platform.features.dynamic_release_support.dynamic_release_support_builder import (  # noqa: E501
    DynamicReleaseSupportPipeline, TABLE_NAME_MAP,
)
from hazard_platform.features.dynamic_release_support.dynamic_release_validation import (  # noqa: E501
    reports_to_qa_frame, run_dynamic_release_validation,
)


# Module-scoped, all three of them, because the `tables` fixture below runs the
# whole DynamicReleaseSupportPipeline and that takes 11.7 s. Function scope
# re-ran it for each of the 13 tests in this file - about 150 s of the unit
# suite spent rebuilding an identical object. Every test here only READS the
# tables (keys, columns, bounds) and `run_dynamic_release_validation` returns
# fresh reports rather than annotating its input, so there is nothing to leak
# between them. A test that starts mutating `tables` must take a copy.
@pytest.fixture(scope="module")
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


@pytest.fixture(scope="module")
def small_grid():
    return pd.DataFrame({
        "h3_index_res9": ["892a100d003ffff", "892a100d007ffff"],
        "grid_cell_id":  ["g4k_385_1288", "g4k_386_1289"],
        "h3_res7":       ["892a100ffff", "892a100ffff"],
        "h3_res8":       ["892a100d0ffff", "892a100d0ffff"],
        "centroid_lat":  [41.7, 41.75],
        "centroid_lon":  [-71.4, -71.3],
    })


@pytest.fixture(scope="module")
def tables(domain_config, small_grid):
    pipe = DynamicReleaseSupportPipeline(
        domain_config, DynamicReleaseSupportConfig(),
    )
    return pipe.run(
        small_grid, datetime.date(2020, 1, 1), datetime.date(2020, 1, 10),
    )


# ═══════════════════════════════════════════════════════════════════════════
# Pipeline contract
# ═══════════════════════════════════════════════════════════════════════════


class TestPipelineContract:
    def test_produces_all_required_tables(self, tables):
        required = {
            # Antecedent
            "ice_hazard", "snow_hazard", "shedding_support",
            # Wind
            "wind_direction_variability_support",
            "wind_excitation_support",
            "crosswind_support_proxy",
            # Temperature
            "dynamic_release_temperature_support",
            "temperature_transition_support",
            "above_freezing_transition_support",
            "freezing_exit_support",
            # Derived
            "recent_release_support",
            "release_transition_support",
            "asymmetric_loading_support",
            "dynamic_excitation_support",
            "rebound_opportunity_support",
            "line_slap_favorability_baseline_support",
            # Baselines
            "dynamic_release_climatology",
            "dynamic_release_percentiles",
            "line_slap_threshold_support",
            "release_transition_baseline_support",
            # Forecast
            "forecast_temperature", "forecast_radiation",
            "forecast_humidity", "forecast_wind",
        }
        assert required.issubset(set(tables.keys()))

    def test_nonempty_non_forecast_tables(self, tables):
        forecast_keys = {"forecast_temperature", "forecast_radiation",
                         "forecast_humidity", "forecast_wind"}
        for name, df in tables.items():
            if name in forecast_keys:
                continue
            assert len(df) > 0, f"{name} is empty"

    def test_supports_are_bounded(self, tables):
        bounded = {
            "wind_direction_variability_support":
                ("wind_direction_variability", 0.0, 1.0),
            "wind_excitation_support":
                ("wind_excitation_support", 0.0, 1.0),
            "crosswind_support_proxy":
                ("crosswind_support_proxy", 0.0, 1.0),
            "dynamic_release_temperature_support":
                ("dynamic_release_temperature_support", 0.0, 1.0),
            "recent_release_support":
                ("recent_release_support", 0.0, 1.0),
            "release_transition_support":
                ("release_transition_support", 0.0, 1.0),
            "asymmetric_loading_support":
                ("asymmetric_loading_support", 0.0, 1.0),
            "dynamic_excitation_support":
                ("dynamic_excitation_support", 0.0, 1.0),
            "rebound_opportunity_support":
                ("rebound_opportunity_support", 0.0, 1.0),
            "line_slap_favorability_baseline_support":
                ("line_slap_favorability_baseline", 0.0, 1.0),
        }
        for table, (col, lo, hi) in bounded.items():
            df = tables[table]
            v = df[col].dropna()
            assert (v >= lo).all() and (v <= hi).all(), \
                f"{table}.{col} not in [{lo},{hi}]"

    def test_climatology_is_monthly(self, tables):
        clim = tables["dynamic_release_climatology"]
        assert "period_type" in clim.columns
        assert (clim["period_type"] == "monthly").all()

    def test_threshold_regimes(self, tables):
        thr = tables["line_slap_threshold_support"]
        assert set(thr["exposure_regime"]) == {"low", "moderate",
                                                 "high", "severe"}

    def test_table_name_map_coverage(self, tables):
        # Every table we produce is mapped (except threshold_support, which
        # is a static lookup already in the map).
        missing = set(tables.keys()) - set(TABLE_NAME_MAP.keys())
        assert missing == set(), f"unmapped tables: {missing}"


# ═══════════════════════════════════════════════════════════════════════════
# Upstream hazard consumption
# ═══════════════════════════════════════════════════════════════════════════


class TestUpstreamConsumption:
    def test_ice_hazard_override(self, domain_config, small_grid):
        pipe = DynamicReleaseSupportPipeline(
            domain_config, DynamicReleaseSupportConfig(),
        )
        dates = pd.date_range("2020-01-01", periods=5, freq="D")
        ice_override = pd.DataFrame([
            {"h3_index_res9": cell, "date": d.date(),
             "ice_hazard_index": 0.42, "icing_baseline": 0.40}
            for cell in small_grid["h3_index_res9"]
            for d in dates
        ])
        out = pipe.run(
            small_grid, datetime.date(2020, 1, 1), datetime.date(2020, 1, 5),
            ice_hazard=ice_override,
        )
        assert (out["ice_hazard"]["ice_hazard_index"] == 0.42).all()


# ═══════════════════════════════════════════════════════════════════════════
# Validation
# ═══════════════════════════════════════════════════════════════════════════


class TestValidation:
    def test_all_groups_report(self, tables):
        grouped = run_dynamic_release_validation(tables)
        for g in ("dynamic_release", "line_slap", "release_transition"):
            assert len(grouped[g]) > 0

    def test_every_check_passes(self, tables):
        grouped = run_dynamic_release_validation(tables)
        for group_name, reports in grouped.items():
            for rep in reports:
                assert rep.passed, f"{group_name}/{rep.table_name}: {rep.summary}"

    def test_qa_frame_columns(self, tables):
        grouped = run_dynamic_release_validation(tables)
        frame = reports_to_qa_frame(grouped["dynamic_release"])
        for c in ("table_name", "check_name", "passed", "message",
                   "row_count", "run_timestamp"):
            assert c in frame.columns


# ═══════════════════════════════════════════════════════════════════════════
# Mock realism
# ═══════════════════════════════════════════════════════════════════════════


class TestMockRealism:
    def test_ice_hazard_bounded(self, tables):
        v = tables["ice_hazard"]["ice_hazard_index"]
        assert (v >= 0).all() and (v <= 1).all()

    def test_snow_hazard_bounded(self, tables):
        v = tables["snow_hazard"]["snow_hazard_index"]
        assert (v >= 0).all() and (v <= 1).all()

    def test_shedding_probability_and_intensity_bounded(self, tables):
        shed = tables["shedding_support"]
        for c in ("shedding_probability", "shedding_intensity",
                   "snow_shedding_support_index"):
            v = shed[c]
            assert (v >= 0).all() and (v <= 1).all()
