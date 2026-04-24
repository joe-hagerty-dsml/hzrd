"""Tests for wind support configuration models."""

from __future__ import annotations

from pathlib import Path

import pytest

from hazard_platform.config.models import (
    RoughnessClassConfig,
    WindMockConfig,
    WindSupportConfig,
)


class TestWindConfig:
    def test_wind_support_config_valid(self, wind_support_config):
        assert wind_support_config.canonical_grid.fine_resolution == 10
        assert len(wind_support_config.roughness.nlcd_z0_mapping) > 0
        assert wind_support_config.gust_factors.open > 1.0

    def test_roughness_class_validation(self):
        with pytest.raises(ValueError, match="z0_min"):
            RoughnessClassConfig(name="bad", z0_min=1.0, z0_max=0.5)

    def test_wind_mock_speed_range(self):
        with pytest.raises(ValueError, match="speed_range_mps"):
            WindMockConfig(speed_range_mps=(30.0, 5.0))

    def test_gust_factor_lookup(self, wind_support_config):
        gf = wind_support_config.gust_factors
        assert gf.get_factor("smooth") == 1.45
        assert gf.get_factor("urban") == 2.00
        # Unknown class falls back to "open"
        assert gf.get_factor("unknown") == gf.open

    def test_load_wind_support_yaml(self, configs_dir):
        config_path = configs_dir / "domain" / "wind_support.yaml"
        if config_path.exists():
            from hazard_platform.config.loader import load_wind_support_config
            config = load_wind_support_config(config_path)
            assert config.roughness.nlcd_z0_mapping[11] == 0.001
            assert config.gust_factors.urban == 2.00
