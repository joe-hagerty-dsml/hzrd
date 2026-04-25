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
            "terrain_elevation": {"elevation_m"},
            "terrain_slope": {"slope_deg"},
            "terrain_aspect": {"aspect_deg"},
            "terrain_flow_accumulation": {"flow_accumulation"},
            "terrain_topographic_wetness_index": {"twi"},
            "terrain_relief_position": {"relief_position"},
            "terrain_wind_exposure": {"wind_exposure"},
            "terrain_wind_shelter": {"wind_shelter"},
            "terrain_solar_exposure": {"solar_exposure"},
            "terrain_roughness_length": {"z0_m"},
            "terrain_land_water_class": {"land_water_class"},
            "terrain_coastal_exposure": {"coastal_exposure", "distance_to_coast_km"},
            "terrain_open_water_adjacency": {"open_water_fraction"},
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
            ("terrain_wind_exposure", "wind_exposure", 0.0, 1.0),
            ("terrain_wind_shelter", "wind_shelter", 0.0, 1.0),
            ("terrain_solar_exposure", "solar_exposure", 0.0, 1.0),
            ("terrain_coastal_exposure", "coastal_exposure", 0.0, 1.0),
            ("terrain_relief_position", "relief_position", -1.0, 1.0),
            ("terrain_open_water_adjacency", "open_water_fraction", 0.0, 1.0),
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
        exp = outputs["terrain_wind_exposure"]["wind_exposure"].to_numpy()
        shel = outputs["terrain_wind_shelter"]["wind_shelter"].to_numpy()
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
            outputs["terrain_flow_accumulation"].sort_values("hex_id").reset_index(drop=True)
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
        assert (outputs["terrain_elevation"]["config_version"] == "99.0-test").all()
        # Stronger decay -> smaller exposure values for the same distances.
        ce_strong = outputs["terrain_coastal_exposure"]["coastal_exposure"].to_numpy()
        default_outputs = TerrainFoundationPipeline().run(terrain_df, landcover_df, coast_df)
        ce_default = default_outputs["terrain_coastal_exposure"]["coastal_exposure"].to_numpy()
        assert np.all(ce_strong <= ce_default + 1e-9)
