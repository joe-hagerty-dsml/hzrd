"""Base abstractions shared by every foundational engine."""

from hazard_platform.foundation._base.engine import FoundationEngine
from hazard_platform.foundation._base.pipeline import FoundationEnginePipeline
from hazard_platform.foundation._base.schemas import (
    FOUNDATION_METADATA_FIELDS,
    FOUNDATION_SPATIAL_FIELDS,
    FOUNDATION_TEMPORAL_FIELDS,
    foundation_table_schema,
)

__all__ = [
    "FOUNDATION_METADATA_FIELDS",
    "FOUNDATION_SPATIAL_FIELDS",
    "FOUNDATION_TEMPORAL_FIELDS",
    "FoundationEngine",
    "FoundationEnginePipeline",
    "foundation_table_schema",
]
