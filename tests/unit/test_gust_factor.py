"""Tests for gust factor derivation."""

from __future__ import annotations

import pandas as pd
import pytest

from hazard_platform.etl.silver.wind_derivatives import GustFactorDeriver


class TestGustFactorDeriver:
    def test_gust_factor_values(self, wind_support_config):
        deriver = GustFactorDeriver(wind_support_config.gust_factors)
        df = pd.DataFrame({
            "h3_index_res9": ["a", "b", "c", "d", "e"],
            "centroid_lat": [41.5] * 5,
            "centroid_lon": [-71.5] * 5,
            "valid_from": ["2020-01-01"] * 5,
            "valid_to": [None] * 5,
            "roughness_class": ["smooth", "open", "rough", "very_rough", "urban"],
            "_is_mock": [True] * 5,
        })
        result = deriver.derive(df)
        factors = result["gust_factor"].tolist()
        assert factors[0] == 1.45   # smooth
        assert factors[1] == 1.55   # open
        assert factors[2] == 1.70   # rough
        assert factors[3] == 1.85   # very_rough
        assert factors[4] == 2.00   # urban

    def test_all_factors_gt_one(self, wind_support_config):
        deriver = GustFactorDeriver(wind_support_config.gust_factors)
        df = pd.DataFrame({
            "h3_index_res9": ["a"],
            "centroid_lat": [41.5],
            "centroid_lon": [-71.5],
            "valid_from": ["2020-01-01"],
            "valid_to": [None],
            "roughness_class": ["open"],
            "_is_mock": [True],
        })
        result = deriver.derive(df)
        assert (result["gust_factor"] > 1.0).all()
