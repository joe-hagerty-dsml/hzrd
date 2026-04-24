"""Tests for corrosion support configuration models."""

from __future__ import annotations

import pytest

from hazard_platform.features.corrosion_support.config import (
    ChemistryMappingsConfig,
    ChemistryWeightsConfig,
    CorrosionClippingConfig,
    CorrosionClimatologyConfig,
    CorrosionForecastConfig,
    CorrosionMockConfig,
    CorrosionSupportConfig,
    CorrosionUnitsConfig,
    MarineExposureConfig,
    WetnessThresholdConfig,
)


class TestCorrosionSupportConfig:
    def test_defaults(self):
        cfg = CorrosionSupportConfig()
        assert cfg.units.chloride_deposition == "mg/m2/day"
        assert cfg.mock.seed == 200
        assert len(cfg.climatology.percentiles) == 7
        assert cfg.clipping.tow_max == 1.0
        assert len(cfg.forecast.horizons_hours) == 7

    def test_mock_config_defaults(self):
        cfg = CorrosionMockConfig()
        assert cfg.chloride_dry_range_mg_m2_day == (0.5, 50.0)
        assert cfg.max_coast_distance_km == 60.0

    def test_clipping_defaults(self):
        cfg = CorrosionClippingConfig()
        assert cfg.chloride_loading_min == 0.0
        assert cfg.chloride_loading_max == 200.0
        assert cfg.corrosion_baseline_max == 1.0

    def test_wetness_threshold_defaults(self):
        cfg = WetnessThresholdConfig()
        assert cfg.humidity_wet_threshold_pct == 80.0
        assert cfg.humidity_dry_threshold_pct == 60.0
        assert cfg.precipitation_wet_threshold_mm == 0.5

    def test_marine_exposure_defaults(self):
        cfg = MarineExposureConfig()
        assert cfg.lambda_decay_km == 0.15
        assert cfg.marine_amplification_factor == 1.5

    def test_chemistry_weights_defaults(self):
        cfg = ChemistryWeightsConfig()
        assert cfg.chloride_dry_weight == 0.4
        assert cfg.sulfur_dry_weight == 0.6

    def test_chemistry_mappings_defaults(self):
        cfg = ChemistryMappingsConfig()
        assert "low" in cfg.chloride_exposure_regime
        assert "C1" in cfg.corrosivity_category
        assert "tau1" in cfg.tow_class
        assert len(cfg.corrosivity_category) == 6

    def test_full_config_custom(self):
        cfg = CorrosionSupportConfig(
            mock=CorrosionMockConfig(seed=42),
            climatology=CorrosionClimatologyConfig(percentiles=[50, 90]),
        )
        assert cfg.mock.seed == 42
        assert cfg.climatology.percentiles == [50, 90]

    def test_forecast_config(self):
        cfg = CorrosionForecastConfig()
        assert 24 in cfg.horizons_hours
        assert cfg.issue_frequency_hours == 6
