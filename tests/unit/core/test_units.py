"""Unit tests for core/units.py."""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.core import units


@pytest.mark.unit
class TestTemperature:
    def test_celsius_kelvin_roundtrip(self) -> None:
        c = np.array([0.0, 25.0, -40.0])
        assert np.allclose(units.kelvin_to_celsius(units.celsius_to_kelvin(c)), c)


@pytest.mark.unit
class TestPrecipitation:
    def test_inch_mm_roundtrip(self) -> None:
        inches = np.array([0.0, 1.0, 2.5])
        assert np.allclose(units.mm_to_inches(units.inches_to_mm(inches)), inches)


@pytest.mark.unit
class TestWind:
    def test_mph_ms_roundtrip(self) -> None:
        mph = np.array([0.0, 30.0, 60.0])
        assert np.allclose(units.ms_to_mph(units.mph_to_ms(mph)), mph)

    def test_kmh_ms_roundtrip(self) -> None:
        kmh = np.array([0.0, 50.0, 100.0])
        assert np.allclose(units.ms_to_kmh(units.kmh_to_ms(kmh)), kmh)
