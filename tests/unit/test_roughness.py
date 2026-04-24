"""Tests for roughness derivation."""

from __future__ import annotations

import pandas as pd
import pytest

from hazard_platform.etl.silver.wind_derivatives import RoughnessDeriver


class TestRoughnessDeriver:
    def test_all_nlcd_classes_mapped(self, wind_support_config):
        deriver = RoughnessDeriver(wind_support_config.roughness)
        df = pd.DataFrame({
            "h3_index_res9": ["a", "b", "c"],
            "centroid_lat": [41.5, 41.6, 41.7],
            "centroid_lon": [-71.5, -71.4, -71.3],
            "valid_from": ["2020-01-01"] * 3,
            "valid_to": [None] * 3,
            "nlcd_class": [21, 42, 11],
            "_is_mock": [True] * 3,
        })
        result = deriver.derive(df)
        assert "z0_m" in result.columns
        assert result["z0_m"].notna().all()

    def test_z0_in_range(self, wind_support_config):
        deriver = RoughnessDeriver(wind_support_config.roughness)
        df = pd.DataFrame({
            "h3_index_res9": [f"cell_{i}" for i in range(14)],
            "centroid_lat": [41.5] * 14,
            "centroid_lon": [-71.5] * 14,
            "valid_from": ["2020-01-01"] * 14,
            "valid_to": [None] * 14,
            "nlcd_class": [11, 21, 22, 23, 24, 31, 41, 42, 43, 52, 71, 82, 90, 95],
            "_is_mock": [True] * 14,
        })
        result = deriver.derive(df)
        assert (result["z0_m"] >= 0).all()
        assert (result["z0_m"] <= 5.0).all()

    def test_roughness_class_assignment(self, wind_support_config):
        deriver = RoughnessDeriver(wind_support_config.roughness)
        df = pd.DataFrame({
            "h3_index_res9": ["a", "b", "c"],
            "centroid_lat": [41.5] * 3,
            "centroid_lon": [-71.5] * 3,
            "valid_from": ["2020-01-01"] * 3,
            "valid_to": [None] * 3,
            "nlcd_class": [11, 71, 24],  # water=0.001, grass=0.03, urban=2.0
            "_is_mock": [True] * 3,
        })
        result = deriver.derive(df)
        classes = result["roughness_class"].tolist()
        assert classes[0] == "smooth"   # 0.001
        assert classes[1] == "open"     # 0.03
        assert classes[2] == "urban"    # 2.0
