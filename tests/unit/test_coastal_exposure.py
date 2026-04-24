"""Tests for coastal exposure derivation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.config.models import CoastalExposureConfig
from hazard_platform.etl.silver.wind_derivatives import CoastalExposureDeriver


class TestCoastalExposureDeriver:
    def test_marine_exposure_range(self):
        config = CoastalExposureConfig(lambda_decay=0.1)
        deriver = CoastalExposureDeriver(config)
        df = pd.DataFrame({
            "h3_index_res9": ["a", "b", "c"],
            "centroid_lat": [41.5] * 3,
            "centroid_lon": [-71.5] * 3,
            "valid_from": ["2020-01-01"] * 3,
            "valid_to": [None] * 3,
            "distance_to_coast_km": [0.0, 10.0, 50.0],
            "_is_mock": [True] * 3,
        })
        result = deriver.derive(df)
        assert (result["marine_exposure"] >= 0).all()
        assert (result["marine_exposure"] <= 1).all()

    def test_exposure_monotonic_with_distance(self):
        config = CoastalExposureConfig(lambda_decay=0.1)
        deriver = CoastalExposureDeriver(config)
        df = pd.DataFrame({
            "h3_index_res9": [f"c{i}" for i in range(5)],
            "centroid_lat": [41.5] * 5,
            "centroid_lon": [-71.5] * 5,
            "valid_from": ["2020-01-01"] * 5,
            "valid_to": [None] * 5,
            "distance_to_coast_km": [0.0, 5.0, 10.0, 20.0, 50.0],
            "_is_mock": [True] * 5,
        })
        result = deriver.derive(df)
        exposures = result["marine_exposure"].tolist()
        # Closer to coast = higher exposure
        for i in range(len(exposures) - 1):
            assert exposures[i] >= exposures[i + 1]

    def test_zero_distance_exposure(self):
        config = CoastalExposureConfig(lambda_decay=0.1)
        deriver = CoastalExposureDeriver(config)
        df = pd.DataFrame({
            "h3_index_res9": ["a"],
            "centroid_lat": [41.5],
            "centroid_lon": [-71.5],
            "valid_from": ["2020-01-01"],
            "valid_to": [None],
            "distance_to_coast_km": [0.0],
            "_is_mock": [True],
        })
        result = deriver.derive(df)
        np.testing.assert_almost_equal(result["marine_exposure"].iloc[0], 1.0, decimal=5)
