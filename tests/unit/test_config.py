"""Tests for configuration loading and validation."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest
import yaml

from hazard_platform.config.loader import (
    load_catalog_config,
    load_domain_config,
    load_pipeline_config,
)
from hazard_platform.config.models import BoundingBox, CatalogConfig, DomainConfig


class TestBoundingBox:
    def test_valid_bbox(self):
        bbox = BoundingBox(min_lon=-71.9, max_lon=-71.1, min_lat=41.0, max_lat=42.0)
        assert bbox.min_lon == -71.9
        assert bbox.max_lat == 42.0

    def test_invalid_lon_order(self):
        with pytest.raises(ValueError, match="min_lon"):
            BoundingBox(min_lon=-71.0, max_lon=-71.9, min_lat=41.0, max_lat=42.0)

    def test_invalid_lat_order(self):
        with pytest.raises(ValueError, match="min_lat"):
            BoundingBox(min_lon=-72.0, max_lon=-71.0, min_lat=42.0, max_lat=41.0)


class TestDomainConfig:
    def test_valid_config(self, ri_domain_config):
        assert ri_domain_config.name == "rhode_island_test"
        assert ri_domain_config.h3_resolution == 9
        assert ri_domain_config.mock.seed == 42

    def test_parent_resolutions_sorted(self, ri_domain_config):
        config = DomainConfig(
            **{**ri_domain_config.model_dump(), "h3_parent_resolutions": [8, 5, 7]}
        )
        assert config.h3_parent_resolutions == [5, 7, 8]


class TestCatalogConfig:
    def test_local_backend_requires_root_path(self):
        with pytest.raises(ValueError, match="root_path"):
            CatalogConfig(backend="local")

    def test_unity_backend_requires_catalog_name(self):
        with pytest.raises(ValueError, match="catalog_name"):
            CatalogConfig(backend="unity_catalog")

    def test_valid_local_config(self):
        config = CatalogConfig(backend="local", root_path="./output")
        assert config.root_path == "./output"


class TestConfigLoader:
    def test_load_domain_config_from_file(self, configs_dir):
        config_path = configs_dir / "domain" / "rhode_island.yaml"
        if config_path.exists():
            config = load_domain_config(config_path)
            assert config.name == "rhode_island"
            assert config.state_fips == "44"

    def test_load_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_domain_config("/nonexistent/path.yaml")

    def test_env_var_interpolation(self):
        os.environ["TEST_DATA_ROOT"] = "/tmp/test_data"
        try:
            config_data = {
                "bronze": {
                    "sources": {
                        "test": {
                            "input_path": "${TEST_DATA_ROOT}/raw",
                            "file_format": "parquet",
                            "schema_name": "test",
                        }
                    }
                }
            }
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".yaml", delete=False
            ) as f:
                yaml.dump(config_data, f)
                tmp_path = f.name

            config = load_pipeline_config(tmp_path, "bronze")
            assert config.sources["test"].input_path == "/tmp/test_data/raw"
        finally:
            os.environ.pop("TEST_DATA_ROOT", None)
            Path(tmp_path).unlink(missing_ok=True)
