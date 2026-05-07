"""Unit conversions used by ingestion and validation."""

from __future__ import annotations

import numpy as np

_KELVIN_OFFSET = 273.15
_MM_PER_INCH = 25.4
_MS_PER_MPH = 0.44704
_MS_PER_KMH = 1000.0 / 3600.0


def _as_array(x):
    return np.asarray(x, dtype=np.float64)


def celsius_to_kelvin(celsius):
    return _as_array(celsius) + _KELVIN_OFFSET


def kelvin_to_celsius(kelvin):
    return _as_array(kelvin) - _KELVIN_OFFSET


def mm_to_inches(mm):
    return _as_array(mm) / _MM_PER_INCH


def inches_to_mm(inches):
    return _as_array(inches) * _MM_PER_INCH


def ms_to_mph(ms):
    return _as_array(ms) / _MS_PER_MPH


def mph_to_ms(mph):
    return _as_array(mph) * _MS_PER_MPH


def ms_to_kmh(ms):
    return _as_array(ms) / _MS_PER_KMH


def kmh_to_ms(kmh):
    return _as_array(kmh) * _MS_PER_KMH
