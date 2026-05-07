"""Core platform utilities.

Cross-cutting helpers used by every layer (raw / bronze / silver /
foundation / hazards / assets). Sub-modules:

- :mod:`hazard_platform.core.constants` — shared scalar constants.
- :mod:`hazard_platform.core.exceptions` — common exception hierarchy.
- :mod:`hazard_platform.core.units` — unit conversions.
- :mod:`hazard_platform.core.qa` — table-level QA validation framework.

The provenance / metadata envelope is owned by
:mod:`hazard_platform.foundation._base.metadata`; ``core.metadata`` here
re-exports it so consumers see the spec's repository structure.
"""

from __future__ import annotations

from hazard_platform.core.constants import EARTH_RADIUS_M, SECONDS_PER_DAY, SECONDS_PER_HOUR
from hazard_platform.core.exceptions import (
    DomainError,
    QAValidationError,
    UnitConversionError,
)
from hazard_platform.core.qa import QAResult, QASuiteResult, run_qa_suite
from hazard_platform.core.units import (
    celsius_to_kelvin,
    inches_to_mm,
    kelvin_to_celsius,
    kmh_to_ms,
    ms_to_kmh,
    ms_to_mph,
    mph_to_ms,
    mm_to_inches,
)

__all__ = [
    "DomainError",
    "EARTH_RADIUS_M",
    "QAResult",
    "QASuiteResult",
    "QAValidationError",
    "SECONDS_PER_DAY",
    "SECONDS_PER_HOUR",
    "UnitConversionError",
    "celsius_to_kelvin",
    "inches_to_mm",
    "kelvin_to_celsius",
    "kmh_to_ms",
    "mm_to_inches",
    "mph_to_ms",
    "ms_to_kmh",
    "ms_to_mph",
    "run_qa_suite",
]
