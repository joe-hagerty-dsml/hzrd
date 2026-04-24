"""Tests for spatial smoothing utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.config.models import SmoothingConfig
from hazard_platform.spatial.smoothing import apply_spatial_smoothing, build_kernel_weights


class TestSpatialSmoothing:
    def test_gaussian_kernel_weights_decrease(self):
        config = SmoothingConfig(kernel_type="gaussian", bandwidth_m=500.0, min_weight=0.001)
        neighbor_table = pd.DataFrame({
            "h3_index": ["A", "A", "A"],
            "neighbor_index": ["B", "C", "D"],
            "distance_m": [100.0, 500.0, 1000.0],
        })
        weights = build_kernel_weights(neighbor_table, config)
        w = weights.set_index("neighbor_index")["weight"]
        assert w["B"] > w["C"] > w["D"]

    def test_inverse_distance_kernel(self):
        config = SmoothingConfig(kernel_type="inverse_distance", bandwidth_m=500.0, min_weight=0.0)
        neighbor_table = pd.DataFrame({
            "h3_index": ["A", "A"],
            "neighbor_index": ["B", "C"],
            "distance_m": [100.0, 200.0],
        })
        weights = build_kernel_weights(neighbor_table, config)
        assert len(weights) == 2

    def test_uniform_field_unchanged(self):
        config = SmoothingConfig(kernel_type="gaussian", bandwidth_m=500.0, min_weight=0.0)
        kernel_weights = pd.DataFrame({
            "h3_index": ["A", "B"],
            "neighbor_index": ["B", "A"],
            "weight": [1.0, 1.0],
        })
        df = pd.DataFrame({
            "h3_index_res9": ["A", "B"],
            "value": [5.0, 5.0],
        })
        result = apply_spatial_smoothing(df, ["value"], kernel_weights)
        np.testing.assert_allclose(result["value"].values, [5.0, 5.0], atol=0.01)

    def test_smoothing_reduces_variance(self):
        config = SmoothingConfig(kernel_type="gaussian", bandwidth_m=500.0, min_weight=0.0)
        kernel_weights = pd.DataFrame({
            "h3_index": ["A", "A", "B", "B", "C", "C"],
            "neighbor_index": ["B", "C", "A", "C", "A", "B"],
            "weight": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        })
        df = pd.DataFrame({
            "h3_index_res9": ["A", "B", "C"],
            "value": [1.0, 10.0, 5.0],
        })
        result = apply_spatial_smoothing(df, ["value"], kernel_weights, self_weight=0.5)
        assert result["value"].std() < df["value"].std()
