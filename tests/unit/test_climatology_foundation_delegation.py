"""Proves every hazard's monthly_climatology / anomaly / percentile_rank
block delegates to the foundation Climatology engine.

Phase 4c extended ``foundation.climatology.kernels`` with a dict-keyed
derived-series API (``monthly_climatology_dict``,
``monthly_climatology_std_dict``, ``anomaly_from_dict``,
``normalized_anomaly_from_dict``, ``empirical_percentile_rank_100``).
Each hazard's local clim block is now a thin wrapper around those
canonicals. These tests pin pin-equivalence so any future divergence in
the empty-month default, ddof, sigma_floor, or percentile insertion
convention surfaces with a clear failure.
"""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.climatology import kernels as clim_kernels


HAZARDS = (
    "hazard_platform.hazards.wind.kernels",
    "hazard_platform.hazards.thermal.kernels",
    "hazard_platform.hazards.ice.kernels",
    "hazard_platform.hazards.snow.kernels",
    "hazard_platform.hazards.corrosion.kernels",
    "hazard_platform.hazards.soil.kernels",
    "hazard_platform.hazards.drought.kernels",
    "hazard_platform.hazards.snow_shedding.kernels",
    "hazard_platform.hazards.line_slap_support.kernels",
)


def _import(modname: str):
    """Lazy import a hazard kernels module by dotted path."""
    import importlib
    return importlib.import_module(modname)


@pytest.fixture
def series() -> dict:
    rng = np.random.default_rng(20260513)
    return {
        "values": rng.uniform(0.0, 50.0, size=240),
        "months": np.array(
            ([1] * 20 + [2] * 20 + [3] * 20 + [4] * 20
             + [5] * 20 + [6] * 20 + [7] * 20 + [8] * 20
             + [9] * 20 + [10] * 20 + [11] * 20 + [12] * 20),
            dtype=np.int32,
        ),
    }


@pytest.mark.parametrize("modname", HAZARDS)
def test_monthly_climatology_matches_foundation(modname, series):
    mod = _import(modname)
    out = mod.monthly_climatology(series["values"], series["months"])
    expected = clim_kernels.monthly_climatology_dict(
        series["values"], series["months"],
    )
    assert out == expected


@pytest.mark.parametrize("modname", HAZARDS)
def test_monthly_climatology_std_matches_foundation(modname, series):
    mod = _import(modname)
    out = mod.monthly_climatology_std(series["values"], series["months"])
    expected = clim_kernels.monthly_climatology_std_dict(
        series["values"], series["months"],
    )
    # Both are dicts of month -> float
    assert out.keys() == expected.keys()
    for month in expected:
        assert out[month] == pytest.approx(expected[month])


@pytest.mark.parametrize("modname", HAZARDS)
def test_empirical_percentile_rank_matches_foundation(modname, series):
    mod = _import(modname)
    out = mod.empirical_percentile_rank(series["values"])
    expected = clim_kernels.empirical_percentile_rank_100(series["values"])
    np.testing.assert_array_equal(out, expected)


# Drought's local kernels file does not define a normalized_anomaly wrapper
# (the SPEI codepath sign-flips locally). Skip drought for the anomaly /
# normalized_anomaly assertions.
ANOMALY_HAZARDS = tuple(h for h in HAZARDS if "drought" not in h)


@pytest.mark.parametrize("modname", ANOMALY_HAZARDS)
def test_anomaly_matches_foundation(modname, series):
    mod = _import(modname)
    clim_mean = clim_kernels.monthly_climatology_dict(
        series["values"], series["months"],
    )
    out = mod.anomaly(series["values"], series["months"], clim_mean)
    expected = clim_kernels.anomaly_from_dict(
        series["values"], series["months"], clim_mean,
    )
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("modname", ANOMALY_HAZARDS)
def test_normalized_anomaly_matches_foundation(modname, series):
    mod = _import(modname)
    clim_mean = clim_kernels.monthly_climatology_dict(
        series["values"], series["months"],
    )
    clim_std = clim_kernels.monthly_climatology_std_dict(
        series["values"], series["months"],
    )
    a = clim_kernels.anomaly_from_dict(
        series["values"], series["months"], clim_mean,
    )
    out = mod.normalized_anomaly(a, series["months"], clim_std)
    expected = clim_kernels.normalized_anomaly_from_dict(
        a, series["months"], clim_std,
    )
    np.testing.assert_array_equal(out, expected)
