"""Integration tests for end-to-end hazard pipelines.

Each test exercises the full path from mock data generation through
support building to hazard pipeline execution and output validation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def _make_grid(n_cells=5):
    """Create a minimal domain grid for integration tests."""
    return pd.DataFrame({
        "h3_index_res9": [f"cell_{i}" for i in range(n_cells)],
        "grid_cell_id": [f"g4k_{i}" for i in range(n_cells)],
        "h3_res7": [f"p{i}" for i in range(n_cells)],
        "h3_res8": [f"m{i}" for i in range(n_cells)],
        "centroid_lat": np.linspace(41.5, 41.9, n_cells),
        "centroid_lon": np.linspace(-71.5, -71.1, n_cells),
    })


def _make_met(grid, n_days=30):
    """Create minimal meteorological forcing data."""
    dates = pd.date_range("2021-01-01", periods=n_days, freq="D")
    rng = np.random.default_rng(42)
    records = []
    for _, row in grid.iterrows():
        for d in dates:
            doy = d.timetuple().tm_yday
            seasonal = 10.5 + 13 * np.cos(2 * np.pi * (doy - 200) / 365)
            diurnal = rng.uniform(4, 10)
            records.append({
                "h3_index_res9": row["h3_index_res9"],
                "date": d.date(),
                "timestamp": d,
                "temperature_min_c": round(seasonal - diurnal / 2 + rng.normal(0, 2), 1),
                "temperature_max_c": round(seasonal + diurnal / 2 + rng.normal(0, 2), 1),
                "precipitation_mm": max(0, rng.exponential(3)) if rng.random() < 0.35 else 0,
                "relative_humidity_mean_pct": rng.uniform(50, 98),
                "wind_speed_mps": max(0.5, rng.normal(7, 3)),
                "wind_direction_deg": rng.uniform(0, 360),
                "gust_speed_mps": max(1.0, rng.normal(10, 4)),
                "radiation_wm2": max(20, rng.normal(200, 80)),
                "vpd_kpa": max(0, rng.normal(1.5, 0.8)),
            })
    return pd.DataFrame(records)


class TestWindPipelineIntegration:
    def test_end_to_end(self):
        from hazard_platform.hazards.wind.pipeline import WindHazardPipeline
        grid = _make_grid(3)
        met = _make_met(grid, 30)
        support = grid.copy()
        support["elevation_m"] = 50.0
        support["slope_deg"] = 2.0
        support["z0_m"] = 0.5
        support["roughness_class"] = "rough"
        support["distance_to_coast_km"] = 15.0
        support["marine_exposure"] = 0.2
        support["gust_factor"] = 1.7
        result = WindHazardPipeline().run(met, support)
        assert len(result) == 90  # 3 cells * 30 days
        assert "hazard_index" in result.columns
        # ZERO IS LEGITIMATE as of 2026-10-22: the index is the
        # fraction of a fixed physical reference, so a day with no
        # forcing reads as exactly 0.0 rather than the sigmoid's
        # 0.047, which asserted "slightly hazardous" about nothing
        # happening at all.
        assert (result["hazard_index"] >= 0).all()
        assert (result["hazard_index"] < 1).all()


class TestIcePipelineIntegration:
    def test_end_to_end(self):
        from hazard_platform.hazards.ice.pipeline import IceHazardPipeline
        grid = _make_grid(3)
        met = _make_met(grid, 30)
        result = IceHazardPipeline().run(met, grid)
        assert len(result) == 90
        assert "ice_hazard_index" in result.columns
        # ZERO IS LEGITIMATE as of 2026-10-22: the index is the
        # fraction of a fixed physical reference, so a day with no
        # forcing reads as exactly 0.0 rather than the sigmoid's
        # 0.047, which asserted "slightly hazardous" about nothing
        # happening at all.
        assert (result["ice_hazard_index"] >= 0).all()
        assert (result["ice_hazard_index"] < 1).all()


class TestSnowPipelineIntegration:
    def test_end_to_end(self):
        from hazard_platform.hazards.snow.pipeline import SnowHazardPipeline
        grid = _make_grid(3)
        met = _make_met(grid, 30)
        result = SnowHazardPipeline().run(met, grid)
        assert len(result) == 90
        assert "snow_hazard_index" in result.columns
        # ZERO IS LEGITIMATE as of 2026-10-22: the index is the
        # fraction of a fixed physical reference, so a day with no
        # forcing reads as exactly 0.0 rather than the sigmoid's
        # 0.047, which asserted "slightly hazardous" about nothing
        # happening at all.
        assert (result["snow_hazard_index"] >= 0).all()
        assert (result["snow_hazard_index"] < 1).all()


class TestThermalPipelineIntegration:
    def test_end_to_end(self):
        from hazard_platform.hazards.thermal.pipeline import ThermalHazardPipeline
        grid = _make_grid(3)
        met = _make_met(grid, 30)
        support = grid.copy()
        support["elevation_m"] = 50.0
        support["slope_deg"] = 2.0
        result = ThermalHazardPipeline().run(met, support)
        assert len(result) == 90
        assert "thermal_hazard_index" in result.columns
        assert (result["thermal_hazard_index"] > 0).all()
        assert (result["thermal_hazard_index"] < 1).all()


class TestSoilPipelineIntegration:
    def test_end_to_end(self):
        from hazard_platform.hazards.soil.pipeline import SoilHazardPipeline
        grid = _make_grid(3)
        met = _make_met(grid, 30)
        met["temperature_mean_c"] = (met["temperature_min_c"] + met["temperature_max_c"]) / 2
        support = grid.copy()
        support["elevation_m"] = 50.0
        support["slope_deg"] = 2.0
        support["runoff_coefficient"] = 0.3
        support["infiltration_capacity_mm_hr"] = 13.0
        support["drainage_factor"] = 0.5
        support["storage_capacity_mm"] = 150.0
        support["surface_wetness_index"] = 0.4
        support["lateral_redistribution_factor"] = 0.3
        result = SoilHazardPipeline().run(met, support)
        assert len(result) == 90
        assert "hazard_index" in result.columns
        # ZERO IS LEGITIMATE as of 2026-10-22: the index is the
        # fraction of a fixed physical reference, so a day with no
        # forcing reads as exactly 0.0 rather than the sigmoid's
        # 0.047, which asserted "slightly hazardous" about nothing
        # happening at all.
        assert (result["hazard_index"] >= 0).all()
        assert (result["hazard_index"] < 1).all()


class TestCorrosionPipelineIntegration:
    def test_end_to_end(self):
        from hazard_platform.hazards.corrosion.pipeline import CorrosionHazardPipeline
        grid = _make_grid(3)
        met = _make_met(grid, 30)
        # Add humidity columns that corrosion expects
        met["rh_mean_pct"] = met["relative_humidity_mean_pct"]
        met["rh_max_pct"] = met["relative_humidity_mean_pct"] + 5
        met["temperature_mean_c"] = (met["temperature_min_c"] + met["temperature_max_c"]) / 2

        rng = np.random.default_rng(99)
        n = len(met)
        chem = met[["h3_index_res9", "date"]].copy()
        chem["chloride_dry_mg_m2_day"] = rng.uniform(1, 30, n)
        chem["chloride_wet_mg_m2_day"] = rng.uniform(0.5, 20, n)
        chem["chloride_total_mg_m2_day"] = chem["chloride_dry_mg_m2_day"] + chem["chloride_wet_mg_m2_day"]
        chem["chloride_concentration_mg_l"] = rng.uniform(0.5, 10, n)
        chem["sulfur_dry_mg_m2_day"] = rng.uniform(0.5, 15, n)
        chem["sulfur_wet_mg_m2_day"] = rng.uniform(0.2, 8, n)

        support = grid.copy()
        support["marine_exposure"] = 0.3

        result = CorrosionHazardPipeline().run(met, chem, support)
        assert len(result) == 90
        assert "corrosion_hazard_index" in result.columns
        assert (result["corrosion_hazard_index"] > 0).all()
        assert (result["corrosion_hazard_index"] < 1).all()


class TestDroughtPipelineIntegration:
    def test_end_to_end(self):
        from hazard_platform.hazards.drought.pipeline import DroughtHazardPipeline
        grid = _make_grid(3)
        met = _make_met(grid, 120)
        support = grid.copy()
        support["clay_fraction"] = [0.10, 0.25, 0.42]
        support["ra_mj_m2_day"] = 25.0
        result = DroughtHazardPipeline().run(met, support)
        assert len(result) == 360
        for col in (
            "et0_mm", "cwd_mm", "cwd_30d", "cwd_90d",
            "spei_90d", "soil_dryness_persistence_30d",
            "desiccation_favorability", "shrink_swell_exposure",
            "chronic_drought_functional", "drought_hazard_index",
        ):
            assert col in result.columns, f"missing {col}"
        idx = result["drought_hazard_index"].dropna()
        assert ((idx >= 0.0) & (idx <= 1.0)).all()
        # Higher-clay cell should produce more shrink-swell exposure under
        # the same dry forcing.
        cell_ss = result.groupby("h3_index_res9")["shrink_swell_exposure"].mean()
        assert cell_ss["cell_2"] >= cell_ss["cell_0"]


class TestFloodPipelineIntegration:
    def test_end_to_end(self):
        from hazard_platform.hazards.flood.pipeline import FloodHazardPipeline
        grid = _make_grid(3)
        met = _make_met(grid, 120)
        support = grid.copy()
        # Cell 0 = flat valley bottom on clay; cell 2 = steep sandy ridge.
        support["slope_deg"] = [0.5, 5.0, 22.0]
        support["elevation_m"] = [10.0, 60.0, 180.0]
        support["reference_elevation_m"] = 60.0
        support["flow_accumulation"] = [150.0, 40.0, 5.0]
        support["hsg"] = ["D", "B", "A"]
        support["awc_mm"] = 150.0

        result = FloodHazardPipeline().run(met, support)
        assert len(result) == 360
        for col in (
            "liquid_precipitation_mm", "snowfall_swe_mm", "snowmelt_mm",
            "water_input_mm", "runoff_coefficient", "total_runoff_mm",
            "antecedent_wetness_index", "burst_intensity",
            "topographic_wetness_index", "ponding_proxy_mm",
            "inundation_susceptibility", "flood_favorability",
            "chronic_flood_functional", "flood_hazard_index",
        ):
            assert col in result.columns, f"missing {col}"

        idx = result["flood_hazard_index"].dropna()
        assert ((idx >= 0.0) & (idx <= 1.0)).all()

        # The flat, low-lying, high-accumulation cell must be the most
        # flood-prone of the three under identical forcing.
        by_cell = result.groupby("h3_index_res9")["inundation_susceptibility"].mean()
        assert by_cell["cell_0"] > by_cell["cell_1"] > by_cell["cell_2"]
        hazard_by_cell = result.groupby("h3_index_res9")["flood_hazard_index"].mean()
        assert hazard_by_cell["cell_0"] > hazard_by_cell["cell_2"]

    def test_january_forcing_produces_snowpack_and_melt(self):
        """Winter forcing exercises the phase + snowpack + melt path."""
        from hazard_platform.hazards.flood.pipeline import FloodHazardPipeline
        grid = _make_grid(2)
        met = _make_met(grid, 120)
        support = grid.copy()
        support["slope_deg"] = 3.0
        support["elevation_m"] = 50.0
        support["flow_accumulation"] = 40.0
        support["hsg"] = "B"

        result = FloodHazardPipeline().run(met, support)
        # The synthetic series runs Jan-Apr, so some precip falls as snow
        # and the pack releases it as the season warms.
        assert result["snowfall_swe_mm"].sum() > 0.0
        assert result["snowmelt_mm"].sum() > 0.0
        # Melt is bounded by everything that ever fell as snow - but compare
        # at the precision the columns are EMITTED at. `snowfall_swe_mm` and
        # `snowmelt_mm` are rounded to 3 dp, so summing them admits up to
        # rows * 0.0005 mm of rounding drift in either direction. The former
        # 1e-6 tolerance was passing by luck: it broke the moment flood's
        # radiation became a live input instead of a constant, which shifted
        # melt enough to tip the rounding.
        rounding_bound = len(result) * 0.0005
        snowfall = result["snowfall_swe_mm"].sum()
        melt = result["snowmelt_mm"].sum()
        assert melt <= snowfall + rounding_bound
        # And the stronger statement the bound above would otherwise hide:
        # the pack fully releases over this series, so melt should EQUAL
        # snowfall to within that same rounding, not merely stay under it.
        assert abs(melt - snowfall) <= rounding_bound
        final_pack = result.groupby("h3_index_res9")["snowpack_swe_mm"].last()
        assert (final_pack.abs() < 1e-9).all()


class TestSnowSheddingPipelineIntegration:
    """End-to-end integration of 5E precursors → 5F shedding model → gold output."""

    def _build_ri_grid(self, n_cells=3):
        """Grid with full spatial metadata that the 5E pipeline requires."""
        return pd.DataFrame({
            "h3_index_res9": [f"cell_{i}" for i in range(n_cells)],
            "grid_cell_id":  [f"g4k_{i}" for i in range(n_cells)],
            "h3_res7":       [f"p{i}" for i in range(n_cells)],
            "h3_res8":       [f"m{i}" for i in range(n_cells)],
            "centroid_lat":  np.linspace(41.5, 41.9, n_cells),
            "centroid_lon":  np.linspace(-71.5, -71.1, n_cells),
        })

    def _domain_config(self):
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

    def test_end_to_end(self):
        import datetime

        from hazard_platform.hazards.snow_shedding.config import (
            SnowSheddingModelConfig,
        )
        from hazard_platform.hazards.snow_shedding.shedding_pipeline import (
            SnowSheddingSupportPipeline,
        )
        from hazard_platform.features.snow_shedding_support.config import (
            SheddingSupportConfig,
        )
        from hazard_platform.features.snow_shedding_support.shedding_support_builder import (  # noqa: E501
            SheddingSupportPipeline,
        )

        grid = self._build_ri_grid(3)
        domain = self._domain_config()

        # 1) Build 5E precursors
        precursors = SheddingSupportPipeline(
            domain, SheddingSupportConfig(),
        ).run(grid, datetime.date(2020, 1, 1), datetime.date(2020, 1, 10))

        # 2) Run 5F shedding model
        result = SnowSheddingSupportPipeline(
            SnowSheddingModelConfig(),
        ).run(precursors, grid, source_forcing="historical")

        # 3 cells × 10 days = 30 rows
        assert len(result) == 30
        assert "snow_shedding_support_index" in result.columns

        idx = result["snow_shedding_support_index"].dropna()
        assert (idx >= 0).all() and (idx <= 1).all()

        # Every required gold column is present
        for col in ("temperature_trigger", "radiation_trigger", "wind_trigger",
                     "load_instability", "retention_loss",
                     "shedding_baseline", "shedding_probability",
                     "shedding_intensity",
                     "cumulative_shedding_opportunity_7d",
                     "chronic_shedding_functional",
                     "shedding_anomaly", "shedding_percentile",
                     "source_forcing", "model_version", "run_id"):
            assert col in result.columns, f"missing {col}"


class TestLineSlapPipelineIntegration:
    """End-to-end: 5G precursors → 5H line slap model → gold output."""

    def _build_ri_grid(self, n_cells=3):
        return pd.DataFrame({
            "h3_index_res9": [f"cell_{i}" for i in range(n_cells)],
            "grid_cell_id":  [f"g4k_{i}" for i in range(n_cells)],
            "h3_res7":       [f"p{i}" for i in range(n_cells)],
            "h3_res8":       [f"m{i}" for i in range(n_cells)],
            "centroid_lat":  np.linspace(41.5, 41.9, n_cells),
            "centroid_lon":  np.linspace(-71.5, -71.1, n_cells),
        })

    def _domain_config(self):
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

    def test_end_to_end(self):
        import datetime

        from hazard_platform.features.dynamic_release_support.config import (
            DynamicReleaseSupportConfig,
        )
        from hazard_platform.features.dynamic_release_support.dynamic_release_support_builder import (  # noqa: E501
            DynamicReleaseSupportPipeline,
        )
        from hazard_platform.hazards.line_slap_support.config import (
            LineSlapModelConfig,
        )
        from hazard_platform.hazards.line_slap_support.line_slap_pipeline import (
            LineSlapSupportPipeline,
        )

        grid = self._build_ri_grid(3)
        domain = self._domain_config()

        # 1) 5G precursors
        precursors = DynamicReleaseSupportPipeline(
            domain, DynamicReleaseSupportConfig(),
        ).run(grid, datetime.date(2020, 1, 1), datetime.date(2020, 1, 10))

        # 2) 5H line slap model
        result = LineSlapSupportPipeline(
            LineSlapModelConfig(),
        ).run(precursors, grid, source_forcing="historical")

        # 3 cells × 10 days = 30 rows
        assert len(result) == 30
        assert "line_slap_support_index" in result.columns

        idx = result["line_slap_support_index"].dropna()
        assert (idx >= 0).all() and (idx <= 1).all()

        for col in ("recent_release_support", "release_transition_support",
                     "asymmetric_loading_support", "dynamic_excitation_support",
                     "rebound_opportunity_support",
                     "line_slap_baseline", "line_slap_probability",
                     "line_slap_intensity",
                     "cumulative_line_slap_opportunity_7d",
                     "chronic_line_slap_functional",
                     "line_slap_anomaly", "line_slap_percentile",
                     "source_forcing", "model_version", "run_id"):
            assert col in result.columns, f"missing {col}"


class TestFrostHeavePipelineIntegration:
    def test_end_to_end(self):
        from hazard_platform.hazards.frost_heave.pipeline import (
            FrostHeaveHazardPipeline,
        )
        grid = _make_grid(3)
        met = _make_met(grid, 120)
        support = grid.copy()
        # Cell 0 = silty, flat, poorly drained (the classic heave setting);
        # cell 2 = sandy, steep, free-draining and effectively frost-immune.
        support["silt_fraction"] = [0.75, 0.40, 0.05]
        support["clay_fraction"] = [0.15, 0.20, 0.05]
        support["awc_mm"] = [200.0, 150.0, 80.0]
        support["slope_deg"] = [0.5, 5.0, 20.0]
        support["flow_accumulation"] = [200.0, 40.0, 5.0]
        support["z0_m"] = 0.1
        support["land_cover_modifier"] = 0.0
        support["drainage_limitation"] = [0.85, 0.4, 0.05]
        support["ra_mj_m2_day"] = 20.0

        result = FrostHeaveHazardPipeline().run(met, support)
        assert len(result) == 360
        for col in (
            "surface_temperature_c", "snowpack_swe_mm", "snow_insulation_damping",
            "freezing_degree_days", "air_freezing_index", "frost_depth_m",
            "frost_penetration_rate_mm_day", "thermal_gradient_c_per_m",
            "capillary_water_supply", "frost_susceptibility",
            "segregation_potential", "heave_rate_mm_day", "cumulative_heave_mm",
            "thaw_weakening_index", "freeze_thaw_cycles_30d",
            "frost_heave_favorability", "chronic_frost_heave_functional",
            "frost_heave_hazard_index",
        ):
            assert col in result.columns, f"missing {col}"

        idx = result["frost_heave_hazard_index"].dropna()
        assert ((idx >= 0.0) & (idx <= 1.0)).all()

        # The silty, flat, poorly drained cell must out-heave the sandy
        # ridge under identical forcing - that ordering is the whole point
        # of the susceptibility term.
        by_cell = result.groupby("h3_index_res9")["frost_susceptibility"].mean()
        assert by_cell["cell_0"] > by_cell["cell_1"] > by_cell["cell_2"]
        heave_by_cell = result.groupby("h3_index_res9")["cumulative_heave_mm"].max()
        assert heave_by_cell["cell_0"] > heave_by_cell["cell_2"]

    def test_winter_forcing_drives_a_frost_front_and_heave(self):
        """Jan-Apr forcing exercises freeze, lensing and the spring thaw."""
        from hazard_platform.hazards.frost_heave.pipeline import (
            FrostHeaveHazardPipeline,
        )
        grid = _make_grid(2)
        met = _make_met(grid, 120)
        support = grid.copy()
        support["silt_fraction"] = 0.6
        support["clay_fraction"] = 0.2
        support["awc_mm"] = 160.0
        support["slope_deg"] = 2.0
        support["flow_accumulation"] = 80.0
        support["drainage_limitation"] = 0.6

        result = FrostHeaveHazardPipeline().run(met, support)
        # A front forms and then leaves again as the season turns.
        assert result["freezing_degree_days"].sum() > 0.0
        assert result["frost_depth_m"].max() > 0.0
        assert result["cumulative_heave_mm"].max() > 0.0
        # Heave never exceeds its configured cap.
        assert result["cumulative_heave_mm"].max() <= 150.0
        # Frost depth stays within the configured maximum.
        assert result["frost_depth_m"].max() <= 3.0


class TestWetDryPipelineIntegration:
    def test_end_to_end(self):
        from hazard_platform.hazards.wet_dry.pipeline import WetDryHazardPipeline
        grid = _make_grid(3)
        met = _make_met(grid, 120)
        support = grid.copy()
        # Cell 0 = expansive clay; cell 2 = non-expansive sand that cycles
        # just as often and moves nothing.
        support["clay_fraction"] = [0.55, 0.30, 0.05]
        support["awc_mm"] = [200.0, 150.0, 90.0]
        support["canopy_fraction"] = [0.1, 0.4, 0.8]
        support["ra_mj_m2_day"] = 22.0

        result = WetDryHazardPipeline().run(met, support)
        assert len(result) == 360
        for col in (
            "soil_saturation", "half_cycle_range", "half_cycle_count",
            "swell_strain", "cycle_damage_increment", "cumulative_cycle_damage",
            "moisture_cycle_amplitude", "surface_wet_dry_cycles",
            "desiccation_crack_depth", "crack_enhanced_infiltration_mm_day",
            "time_of_wetness", "drying_rate", "surface_retention",
            "material_cycling_damage", "shrink_swell_susceptibility",
            "wet_dry_favorability", "chronic_wet_dry_functional",
            "wet_dry_hazard_index",
        ):
            assert col in result.columns, f"missing {col}"

        idx = result["wet_dry_hazard_index"].dropna()
        assert ((idx >= 0.0) & (idx <= 1.0)).all()

        # Susceptibility gates the soil damage: the sand accumulates none
        # however hard its moisture swings.
        by_cell = result.groupby("h3_index_res9")["shrink_swell_susceptibility"].mean()
        assert by_cell["cell_0"] > by_cell["cell_1"] > by_cell["cell_2"]
        assert by_cell["cell_2"] == 0.0
        damage = result.groupby("h3_index_res9")["cumulative_cycle_damage"].max()
        assert damage["cell_2"] == 0.0
        assert damage["cell_0"] >= damage["cell_1"]

    def test_the_sand_still_cycles_it_just_does_not_move(self):
        """Separates the two damage routes.

        A non-expansive soil is exempt from the shrink-swell term but not
        from the surface cycling that attacks coatings and timber, so the
        material term must survive where the soil term is zeroed.
        """
        from hazard_platform.hazards.wet_dry.pipeline import WetDryHazardPipeline
        grid = _make_grid(2)
        met = _make_met(grid, 120)
        support = grid.copy()
        support["clay_fraction"] = 0.05
        support["awc_mm"] = 120.0
        support["canopy_fraction"] = 0.3

        result = WetDryHazardPipeline().run(met, support)
        assert result["cumulative_cycle_damage"].max() == 0.0
        assert result["desiccation_crack_depth"].max() == 0.0
        # The surface still wets and dries.
        assert result["surface_wet_dry_cycles"].max() > 0.0
        assert result["time_of_wetness"].max() > 0.0


class TestSaltSprayPipelineIntegration:
    def test_end_to_end_driven_by_the_wind_hazard(self):
        """Salt spray consumes the Wind hazard's own gold output."""
        from hazard_platform.hazards.salt_spray.pipeline import (
            SaltSprayHazardPipeline,
        )
        from hazard_platform.hazards.wind.pipeline import WindHazardPipeline
        grid = _make_grid(3)
        met = _shared_weather(_make_met(grid, 120), grid)
        support = grid.copy()
        # A coast-normal transect: shoreline, 10 km inland, 30 km inland.
        support["distance_to_coast_km"] = [0.3, 10.0, 30.0]
        support["coast_bearing_deg"] = 200.0
        support["fetch_km"] = 80.0
        support["open_water_fraction"] = 0.7
        support["wind_exposure"] = 0.6
        support["canopy_fraction"] = 0.2
        # Wind-hazard support.
        support["z0_m"] = 0.1
        support["slope_deg"] = 2.0
        support["marine_exposure"] = 0.8
        support["gust_factor"] = 1.7

        wind_gold = WindHazardPipeline().run(met, support)
        result = SaltSprayHazardPipeline().run(
            met, support, wind_gold_df=wind_gold,
        )
        assert len(result) == 360
        for col in (
            "whitecap_fraction", "onshore_alignment", "source_strength",
            "transport_decay_length_km", "airborne_salt_concentration",
            "dry_deposition_mg_m2_day", "wet_deposition_mg_m2_day",
            "total_deposition_mg_m2_day", "washoff_efficiency",
            "surface_salt_load_mg_m2", "esdd_mg_cm2", "flashover_risk",
            "chloride_total_mg_m2_day", "salt_spray_favorability",
            "chronic_salt_functional", "salt_spray_hazard_index",
        ):
            assert col in result.columns, f"missing {col}"

        idx = result["salt_spray_hazard_index"].dropna()
        assert ((idx >= 0.0) & (idx <= 1.0)).all()

        # Exposure must fall inland under identical forcing.
        by_cell = result.groupby("h3_index_res9")["surface_salt_load_mg_m2"].max()
        assert by_cell["cell_0"] > by_cell["cell_1"] > by_cell["cell_2"]

        # It must have taken the sustained column, not the gust: gust speeds
        # fed into a 3.4-power law would produce near-unity whitecaps.
        assert result["wind_speed_mps"].max() <= (
            wind_gold["wind_speed_gust_mps"].max() + 1e-9
        )

    def test_output_feeds_corrosion_without_adaptation(self):
        """The chemistry handoff, end to end.

        Salt spray emits the four chloride columns corrosion consumes as its
        chem_df, so it can replace the constant chemistry stub.
        """
        from hazard_platform.hazards.corrosion.pipeline import (
            CorrosionHazardPipeline,
        )
        from hazard_platform.hazards.salt_spray.pipeline import (
            SaltSprayHazardPipeline,
        )
        grid = _make_grid(2)
        met = _shared_weather(_make_met(grid, 120), grid)
        support = grid.copy()
        support["distance_to_coast_km"] = [0.5, 12.0]
        support["coast_bearing_deg"] = 200.0
        support["marine_exposure_index"] = 0.8

        salt = SaltSprayHazardPipeline().run(met, support)
        chem = salt[[
            "h3_index_res9", "date",
            "chloride_dry_mg_m2_day", "chloride_wet_mg_m2_day",
            "chloride_total_mg_m2_day", "chloride_concentration_mg_l",
        ]]
        corrosion = CorrosionHazardPipeline().run(met, chem, support)
        assert len(corrosion) == 240
        assert corrosion["chloride_loading"].notna().all()
        # The shoreline cell must carry the higher chloride loading.
        by_cell = corrosion.groupby("h3_index_res9")["chloride_loading"].mean()
        assert by_cell["cell_0"] >= by_cell["cell_1"]


class TestWindFatiguePipelineIntegration:
    def test_end_to_end_driven_by_the_wind_hazard(self):
        from hazard_platform.hazards.wind.pipeline import WindHazardPipeline
        from hazard_platform.hazards.wind_fatigue.pipeline import (
            WindFatigueHazardPipeline,
        )
        grid = _make_grid(3)
        met = _make_met(grid, 120)
        support = grid.copy()
        # Roughness transect: open water, farmland, forest.
        support["z0_m"] = [0.0002, 0.03, 1.0]
        support["conductor_diameter_m"] = 0.028
        support["damping_index"] = 0.2
        # Wind-hazard support.
        support["slope_deg"] = 2.0
        support["marine_exposure"] = 0.5
        support["gust_factor"] = 1.7

        wind_gold = WindHazardPipeline().run(met, support)
        result = WindFatigueHazardPipeline().run(
            met, support, wind_gold_df=wind_gold,
        )
        assert len(result) == 360
        for col in (
            "turbulence_intensity", "turbulence_suppression",
            "aeolian_wind_window", "steadiness",
            "vortex_shedding_frequency_hz", "tension_factor",
            "vibration_amplitude_ratio", "bending_strain_ue",
            "cycles_per_day", "above_endurance_limit",
            "daily_damage_increment", "cumulative_fatigue_damage",
            "remaining_life_fraction", "wind_fatigue_favorability",
            "chronic_fatigue_functional", "wind_fatigue_hazard_index",
        ):
            assert col in result.columns, f"missing {col}"

        idx = result["wind_fatigue_hazard_index"].dropna()
        assert ((idx >= 0.0) & (idx <= 1.0)).all()

        # Rough terrain must be PROTECTIVE - the inversion versus Wind
        # Loading, where roughness only reduces speed.
        by_cell = result.groupby("h3_index_res9")["turbulence_suppression"].mean()
        assert by_cell["cell_0"] > by_cell["cell_1"] > by_cell["cell_2"]
        damage = result.groupby("h3_index_res9")["cumulative_fatigue_damage"].max()
        assert damage["cell_0"] >= damage["cell_1"] >= damage["cell_2"]

        # Accumulation is monotone - fatigue does not recover.
        for _, group in result.groupby("h3_index_res9"):
            series = group.sort_values("date")["cumulative_fatigue_damage"]
            assert (series.diff().dropna() >= 0.0).all()

    def test_inverts_the_wind_loading_ranking_on_speed(self):
        """The two wind hazards rank cells OPPOSITELY on wind speed.

        Wind Loading scores extremes; this scores the benign steady band. A
        gale-swept cell is the worst case for loading and the *best* case
        for aeolian fatigue, which is the whole reason this model exists
        separately from the Wind hazard's own monotone fatigue proxy.

        Note the inversion is in speed, not roughness: roughness reduces
        wind speed in the loading model *and* raises turbulence here, so on
        a pure roughness contrast the two agree.

        THE MET SPEEDS HERE USED TO BE CALIBRATED AROUND A DEFECT. This
        docstring said a 2 m/s met wind lands in the 1-7 m/s aeolian band
        because the loading model applies "roughly 3x at z0 = 0.0002" - and
        it did, 5.07x, because ``roughness_factor`` was a GAIN with no
        reference roughness rather than a correction. With the two-step
        log-law conversion the factor at that roughness is 1.12, so a 2 m/s
        met wind reaches the site at 2.28 m/s, which carries 77 microstrain
        against a 150 microstrain endurance limit: no damage, correctly,
        because a 2 m/s wind does not fatigue a conductor.

        So the fixture now puts the site speed in the band on purpose. At
        4.5 m/s met the site sees 5.1 m/s and 173 microstrain, above the
        endurance limit; the gale cell at 20 m/s is swept past the band's
        upper edge entirely and takes zero aeolian damage while carrying
        20x the loading pressure. The coupling the old note described is
        still real - smooth terrain lowers turbulence AND raises site
        speed, pulling in opposite directions - it just no longer needs a
        bug to be visible.
        """
        from hazard_platform.hazards.wind.pipeline import WindHazardPipeline
        from hazard_platform.hazards.wind_fatigue.pipeline import (
            WindFatigueHazardPipeline,
        )
        grid = _make_grid(2)
        met = _make_met(grid, 120)
        breezy, gale = grid["h3_index_res9"].tolist()
        # Identical terrain; one cell sits in the aeolian band, the other is
        # swept by a gale.
        met = met.copy()
        met["wind_speed_mps"] = np.where(
            met["h3_index_res9"] == breezy, 4.5, 20.0,
        )
        support = grid.copy()
        support["z0_m"] = 0.0002
        support["conductor_diameter_m"] = 0.028
        support["damping_index"] = 0.2
        support["slope_deg"] = 2.0
        support["marine_exposure"] = 0.5
        support["gust_factor"] = 1.7

        wind_gold = WindHazardPipeline().run(met, support)
        fatigue = WindFatigueHazardPipeline().run(
            met, support, wind_gold_df=wind_gold,
        )
        loading = wind_gold.groupby("h3_index_res9")["dynamic_pressure_pa"].mean()
        aeolian = fatigue.groupby("h3_index_res9")[
            "cumulative_fatigue_damage"
        ].max()

        # Wind Loading: the gale is far worse.
        assert loading[gale] > 10.0 * loading[breezy]
        # Aeolian fatigue: exactly the other way, and the gale is zero.
        assert aeolian[breezy] > 0.0
        assert aeolian[gale] == pytest.approx(0.0)


def _shared_weather(met: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    """``met`` with every cell given the FIRST cell's weather, verbatim.

    Needed wherever a test varies one support attribute across cells and then
    asserts an ordering: :func:`_make_met` gives each cell its own series, so
    "under identical forcing" in those tests was not true.

    It did not matter while salt spray carried a 2 km inland decay length,
    because ``exp(-d / L)`` then spanned a factor of ~10**6 over a 30 km
    transect and swamped any weather difference. Calibrated against NADP the
    decay is 45 km, the same transect spans only ~1.26x, and the per-cell
    weather differences are LARGER than the effect under test - so the
    ordering flipped and the assertion was measuring noise. Sharing one
    weather series makes distance the only thing that differs.
    """
    first = grid["h3_index_res9"].iloc[0]
    one = met[met["h3_index_res9"] == first].drop(columns=["h3_index_res9"])
    out = pd.concat(
        [one.assign(h3_index_res9=cell) for cell in grid["h3_index_res9"]],
        ignore_index=True,
    )
    return out[met.columns]


def _uniform_met(grid, n_days: int):
    """``_make_met`` with every cell given cell 0's weather.

    ``_make_met`` draws per-cell randomness, so a test that wants to
    isolate geometry or wind has to remove the weather difference first -
    otherwise the thing under test is confounded by the fixture.
    """
    met = _make_met(grid, n_days)
    first = grid["h3_index_res9"].iloc[0]
    template = met[met["h3_index_res9"] == first].sort_values("date")
    blocks = []
    for cell in grid["h3_index_res9"]:
        block = template.copy()
        block["h3_index_res9"] = cell
        blocks.append(block)
    return pd.concat(blocks, ignore_index=True)[met.columns.tolist()]


class TestThermalSagPipelineIntegration:
    def test_end_to_end_driven_by_the_wind_hazard(self):
        from hazard_platform.hazards.thermal_sag.pipeline import (
            ThermalSagHazardPipeline,
        )
        from hazard_platform.hazards.wind.pipeline import WindHazardPipeline
        grid = _make_grid(3)
        # Identical weather across cells, so the only thing varying is
        # geometry - which is precisely the claim under test.
        met = _uniform_met(grid, 120)
        support = grid.copy()
        # Span transect, kept buildable: height rises with span but a little
        # slower, so the clearance margin tightens along the transect.
        support["span_m"] = [120.0, 260.0, 400.0]
        support["attachment_height_m"] = [
            11.0 + 0.030 * s for s in (120.0, 260.0, 400.0)
        ]
        support["design_clearance_m"] = 7.0
        support["conductor_diameter_m"] = 0.028
        support["line_bearing_deg"] = 90.0
        support["current_a"] = 600.0
        # Wind-hazard support.
        support["z0_m"] = 0.1
        support["slope_deg"] = 2.0
        support["marine_exposure"] = 0.3
        support["gust_factor"] = 1.7

        wind_gold = WindHazardPipeline().run(met, support)
        result = ThermalSagHazardPipeline().run(
            met, support, wind_gold_df=wind_gold,
        )
        assert len(result) == 360
        for col in (
            "wind_direction_factor", "calm_index", "conductor_temperature_c",
            "conductor_temperature_rise_c", "heat_balance_residual_w_m",
            "convective_cooling_w_m", "radiative_cooling_w_m",
            "solar_heat_gain_w_m", "joule_heating_w_m", "thermal_elongation",
            "sag_m", "sag_increase_m", "ground_clearance_m",
            "clearance_margin_m", "clearance_violation_risk",
            "thermal_sag_favorability", "chronic_sag_functional",
            "thermal_sag_hazard_index",
        ):
            assert col in result.columns, f"missing {col}"

        idx = result["thermal_sag_hazard_index"].dropna()
        assert ((idx >= 0.0) & (idx <= 1.0)).all()

        # The implicit heat balance must actually have converged.
        assert result["heat_balance_residual_w_m"].abs().max() < 1e-4

        # Conductor temperature is a weather-and-loading property, so it is
        # identical across the three spans...
        by_cell = result.groupby("h3_index_res9")["conductor_temperature_c"].max()
        assert by_cell["cell_0"] == pytest.approx(by_cell["cell_2"], rel=1e-6)
        # ...while the clearance verdict is driven entirely by geometry.
        margin = result.groupby("h3_index_res9")["clearance_margin_m"].min()
        assert margin["cell_0"] > margin["cell_1"] > margin["cell_2"]

    def test_inverts_the_thermal_stress_ranking_on_wind(self):
        """Thermal Stress cannot separate these cells; this model can.

        Thermal Stress scores air temperature, so two cells with identical
        temperature and different wind are identical to it. Here the calm
        one runs far hotter and sags further - which is the whole reason
        this model exists separately.
        """
        from hazard_platform.hazards.thermal.pipeline import ThermalHazardPipeline
        from hazard_platform.hazards.thermal_sag.pipeline import (
            ThermalSagHazardPipeline,
        )
        grid = _make_grid(2)
        # Identical weather across cells, then wind alone is varied.
        met = _uniform_met(grid, 120)
        calm, breezy = grid["h3_index_res9"].tolist()
        met["wind_speed_mps"] = np.where(
            met["h3_index_res9"] == calm, 0.3, 6.0,
        )
        support = grid.copy()
        support["span_m"] = 300.0
        support["attachment_height_m"] = 11.0 + 0.030 * 300.0
        support["design_clearance_m"] = 7.0
        support["conductor_diameter_m"] = 0.028
        support["line_bearing_deg"] = 90.0
        support["current_a"] = 600.0

        stress = ThermalHazardPipeline().run(met, grid)
        sag = ThermalSagHazardPipeline().run(met, support)

        # Identical air temperature, so Thermal Stress sees no difference.
        stress_by_cell = stress.groupby("h3_index_res9")[
            "mean_temperature"
        ].mean()
        assert stress_by_cell[calm] == pytest.approx(
            stress_by_cell[breezy], rel=1e-9,
        )
        # Thermal Sag separates them by tens of degrees of conductor.
        sag_by_cell = sag.groupby("h3_index_res9")[
            "conductor_temperature_c"
        ].max()
        assert sag_by_cell[calm] > sag_by_cell[breezy] + 20.0
        assert (
            sag.groupby("h3_index_res9")["sag_m"].max()[calm]
            > sag.groupby("h3_index_res9")["sag_m"].max()[breezy]
        )


class TestGallopingPipelineIntegration:
    def test_end_to_end_driven_by_the_wind_and_ice_hazards(self):
        """The only hazard fed by TWO real parent golds."""
        from hazard_platform.hazards.galloping.pipeline import (
            GallopingHazardPipeline,
        )
        from hazard_platform.hazards.ice.pipeline import IceHazardPipeline
        from hazard_platform.hazards.wind.pipeline import WindHazardPipeline
        grid = _make_grid(3)
        # Identical weather across cells, so the only thing varying is
        # geometry - which is precisely the claim under test.
        met = _uniform_met(grid, 120)
        support = grid.copy()
        # Span/spacing transect: amplitude grows while the gap it has to
        # close shrinks.
        support["span_m"] = [140.0, 280.0, 420.0]
        support["sag_fraction"] = [0.018, 0.030, 0.042]
        support["phase_spacing_m"] = [6.5, 4.0, 2.8]
        support["line_bearing_deg"] = 90.0
        support["wind_exposure"] = 0.7
        # Wind-hazard support.
        support["z0_m"] = 0.1
        support["slope_deg"] = 2.0
        support["marine_exposure"] = 0.3
        support["gust_factor"] = 1.7

        wind_gold = WindHazardPipeline().run(met, support)
        ice_gold = IceHazardPipeline().run(met, support)
        result = GallopingHazardPipeline().run(
            met, support, wind_gold_df=wind_gold, ice_gold_df=ice_gold,
        )
        assert len(result) == 360
        for col in (
            "ice_load_proxy", "ice_eccentricity", "den_hartog_margin",
            "aerodynamic_instability", "ice_presence", "crosswind_mps",
            "galloping_wind_window", "wind_shelter", "galloping_onset",
            "galloping_amplitude_m", "phase_contact_risk",
            "galloping_episode_days_30d", "galloping_favorability",
            "chronic_galloping_functional", "galloping_hazard_index",
        ):
            assert col in result.columns, f"missing {col}"

        idx = result["galloping_hazard_index"].dropna()
        assert ((idx >= 0.0) & (idx <= 1.0)).all()

        # Instability is a weather property, so it is identical across the
        # three spans...
        instab = result.groupby("h3_index_res9")[
            "aerodynamic_instability"
        ].max()
        assert instab["cell_0"] == pytest.approx(instab["cell_2"], rel=1e-9)
        # ...while whether the motion closes on another phase is decided
        # entirely by geometry.
        contact = result.groupby("h3_index_res9")["phase_contact_risk"].max()
        assert contact["cell_0"] < contact["cell_1"] < contact["cell_2"]

    def test_no_ice_gold_means_no_galloping_however_hard_the_wind_blows(self):
        """A bare conductor is round, and round sections do not gallop."""
        from hazard_platform.hazards.galloping.pipeline import (
            GallopingHazardPipeline,
        )
        grid = _make_grid(2)
        met = _uniform_met(grid, 90)
        # Squarely inside the excitation band and squarely in the glaze
        # temperature range: every leg but the ice is present.
        met["wind_speed_mps"] = 10.0
        met["wind_direction_deg"] = 0.0
        support = grid.copy()
        support["line_bearing_deg"] = 90.0

        result = GallopingHazardPipeline().run(met, support)
        assert (result["galloping_onset"] == 0.0).all()
        assert (result["galloping_amplitude_m"] == 0.0).all()
        # The near-miss diagnostic still records that the wind was right.
        assert result["galloping_favorability"].max() > 0.0

    def test_inverts_the_ice_hazard_ranking_on_deposit_load(self):
        """Ice Accretion ranks by mass; this model inverts that ranking.

        The ice gold is synthesized here rather than run, because the real
        Ice pipeline's load is a function of weather and varying the weather
        would confound the thing under test. What is being checked is the
        mapping from load to instability, not how load arises.
        """
        from hazard_platform.hazards.galloping.pipeline import (
            GallopingHazardPipeline,
        )
        grid = _make_grid(2)
        met = _uniform_met(grid, 90)
        met["wind_speed_mps"] = 10.0
        met["wind_direction_deg"] = 0.0
        light, heavy = grid["h3_index_res9"].tolist()
        support = grid.copy()
        support["span_m"] = 300.0
        support["sag_fraction"] = 0.03
        support["phase_spacing_m"] = 4.0
        support["line_bearing_deg"] = 90.0
        support["wind_exposure"] = 0.7

        ice_gold = met[["h3_index_res9", "date"]].copy()
        ice_gold["cumulative_icing_exposure_3d"] = np.where(
            ice_gold["h3_index_res9"] == light, 2.0, 9.0,
        )
        result = GallopingHazardPipeline().run(
            met, support, ice_gold_df=ice_gold,
        )
        onset = result.groupby("h3_index_res9")["galloping_onset"].mean()
        load = result.groupby("h3_index_res9")["ice_load_proxy"].mean()
        # The heavy cell carries 4.5x the ice...
        assert load[heavy] > 4.0 * load[light]
        # ...and is the SAFER of the two, because a thick deposit tends back
        # toward a symmetric, stable section. Ranking on the Ice hazard
        # index would put these two the other way round.
        assert onset[heavy] < onset[light]

    def test_orientation_alone_changes_the_answer(self):
        from hazard_platform.hazards.galloping.pipeline import (
            GallopingHazardPipeline,
        )
        grid = _make_grid(2)
        met = _uniform_met(grid, 90)
        met["wind_speed_mps"] = 10.0
        met["wind_direction_deg"] = 0.0
        crossed, aligned = grid["h3_index_res9"].tolist()
        support = grid.copy()
        support["line_bearing_deg"] = np.where(
            support["h3_index_res9"] == crossed, 90.0, 0.0,
        )
        ice_gold = met[["h3_index_res9", "date"]].copy()
        ice_gold["cumulative_icing_exposure_3d"] = 2.0

        result = GallopingHazardPipeline().run(
            met, support, ice_gold_df=ice_gold,
        )
        onset = result.groupby("h3_index_res9")["galloping_onset"].max()
        # Identical weather, identical ice, identical geometry. The line is
        # simply turned into the wind, and the hazard disappears.
        assert onset[crossed] > 0.3
        assert onset[aligned] == 0.0
