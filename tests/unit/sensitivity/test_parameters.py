"""Tests for the per-hazard parameter manifests."""

from __future__ import annotations

import pytest

from hazard_platform.sensitivity.parameters import (
    ALL_MANIFESTS,
    HazardParameterManifest,
    ParameterSpec,
)


@pytest.mark.unit
def test_all_16_hazards_have_a_manifest() -> None:
    expected = {
        "wind", "drought", "ice", "snow", "soil", "thermal", "corrosion",
        "snow_shedding", "line_slap", "flood", "frost_heave", "wet_dry",
        "salt_spray", "wind_fatigue", "thermal_sag", "galloping",
    }
    assert set(ALL_MANIFESTS) == expected


@pytest.mark.unit
def test_every_parameter_has_a_known_source() -> None:
    valid = {"met", "support", "chem"}
    for manifest in ALL_MANIFESTS.values():
        for param in manifest.parameters:
            assert param.source in valid, (manifest.hazard_key, param.name)


@pytest.mark.unit
def test_every_parameter_low_le_baseline_le_high() -> None:
    for manifest in ALL_MANIFESTS.values():
        for p in manifest.parameters:
            assert p.low <= p.baseline <= p.high, (manifest.hazard_key, p.name)


@pytest.mark.unit
def test_parameter_spec_perturbed_scales() -> None:
    p = ParameterSpec("x", "met", baseline=10.0, low=1.0, high=20.0,
                      units="m", description="x")
    assert p.perturbed(1.05) == pytest.approx(10.5)
    assert p.perturbed(0.95) == pytest.approx(9.5)


@pytest.mark.unit
def test_output_columns_are_set() -> None:
    for manifest in ALL_MANIFESTS.values():
        assert isinstance(manifest, HazardParameterManifest)
        assert manifest.output_col
