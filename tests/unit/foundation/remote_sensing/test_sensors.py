"""Tests for the sensor/product registry."""

from __future__ import annotations

import pytest

from hazard_platform.foundation.remote_sensing.config import SensorProductDescriptor
from hazard_platform.foundation.remote_sensing.sensors import SensorRegistry


@pytest.mark.unit
def test_default_registry_seeded() -> None:
    reg = SensorRegistry()
    assert len(reg) >= 6
    desc = reg.lookup("MODIS", "MOD13Q1")
    assert desc.variable == "ndvi"


@pytest.mark.unit
def test_distinct_variables() -> None:
    reg = SensorRegistry()
    variables = reg.variables()
    assert "ndvi" in variables
    assert "soil_moisture" in variables
    # ndvi appears across multiple sensors but is listed once.
    assert variables.count("ndvi") == 1


@pytest.mark.unit
def test_duplicate_registration_rejected() -> None:
    reg = SensorRegistry(products=[])
    reg.register(SensorProductDescriptor(
        source_sensor="X", source_product="P", variable="v", native_resolution_m=10.0,
    ))
    with pytest.raises(ValueError, match="already registered"):
        reg.register(SensorProductDescriptor(
            source_sensor="X", source_product="P", variable="v", native_resolution_m=20.0,
        ))


@pytest.mark.unit
def test_unknown_lookup_raises() -> None:
    reg = SensorRegistry(products=[])
    with pytest.raises(KeyError, match="not registered"):
        reg.lookup("MODIS", "nope")
