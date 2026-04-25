"""Base abstractions shared by every foundational engine."""

from hazard_platform.foundation._base.metadata import (
    CANONICAL_MODE_HISTORICAL,
    CANONICAL_MODE_LONG_TERM,
    CANONICAL_MODE_MEDIUM_TERM,
    CANONICAL_MODE_SHORT_TERM,
    VALID_MODES,
    canonical_metadata_columns,
)
from hazard_platform.foundation._base.pipeline import FoundationEnginePipeline
from hazard_platform.foundation._base.schemas import (
    FOUNDATION_METADATA_FIELDS,
    FOUNDATION_SPATIAL_FIELDS,
    FOUNDATION_TEMPORAL_FIELDS,
    foundation_table_schema,
)

__all__ = [
    "CANONICAL_MODE_HISTORICAL",
    "CANONICAL_MODE_LONG_TERM",
    "CANONICAL_MODE_MEDIUM_TERM",
    "CANONICAL_MODE_SHORT_TERM",
    "FOUNDATION_METADATA_FIELDS",
    "FOUNDATION_SPATIAL_FIELDS",
    "FOUNDATION_TEMPORAL_FIELDS",
    "VALID_MODES",
    "FoundationEnginePipeline",
    "canonical_metadata_columns",
    "foundation_table_schema",
]
