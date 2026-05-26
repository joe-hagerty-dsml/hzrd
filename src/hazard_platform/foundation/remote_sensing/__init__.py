"""Observation and Remote Sensing Fusion Framework (Level 1D).

Satellite/observation ingestion, QA masks, temporal compositing, temporal +
spatial gap fill, and multi-source confidence-weighted fusion.

Phase 5d (2026-05-26): activated. The 4 ``foundation.remote_sensing_*`` tables
are produced by :class:`RemoteSensingFrameworkPipeline` from a long-format
observation frame. Raster-granule file reading (``ingestion.ingest_raster``)
remains a documented TODO pending rioxarray + real granules; everything else
operates on already-loaded pandas frames. Sensor-QA-band decoding is upstream
(it sets the boolean ``*_flag`` columns this layer consumes).
"""

from __future__ import annotations

from hazard_platform.foundation.remote_sensing import contracts as _contracts  # noqa: F401
from hazard_platform.foundation.remote_sensing.compositing import (
    composite_daily,
    composite_window,
)
from hazard_platform.foundation.remote_sensing.config import (
    COMPOSITE_METHODS,
    MASK_KINDS,
    RemoteSensingFrameworkConfig,
    SensorProductDescriptor,
)
from hazard_platform.foundation.remote_sensing.fusion import (
    confidence_weighted_blend,
    fuse_observations,
)
from hazard_platform.foundation.remote_sensing.gap_fill import (
    fill_spatial_gaps,
    fill_temporal_gaps,
)
from hazard_platform.foundation.remote_sensing.ingestion import (
    ingest_observation_frame,
    ingest_raster,
)
from hazard_platform.foundation.remote_sensing.pipeline import (
    RemoteSensingFrameworkPipeline,
)
from hazard_platform.foundation.remote_sensing.qa_masks import (
    apply_cloud_mask,
    apply_qa_masks,
    apply_snow_mask,
    apply_water_mask,
)
from hazard_platform.foundation.remote_sensing.sensors import (
    SensorRegistry,
    list_supported_sensors,
)
from hazard_platform.foundation.remote_sensing.validation import (
    validate_observation_frame,
)

__all__ = [
    "COMPOSITE_METHODS",
    "MASK_KINDS",
    "RemoteSensingFrameworkConfig",
    "RemoteSensingFrameworkPipeline",
    "SensorProductDescriptor",
    "SensorRegistry",
    "apply_cloud_mask",
    "apply_qa_masks",
    "apply_snow_mask",
    "apply_water_mask",
    "composite_daily",
    "composite_window",
    "confidence_weighted_blend",
    "fill_spatial_gaps",
    "fill_temporal_gaps",
    "fuse_observations",
    "ingest_observation_frame",
    "ingest_raster",
    "list_supported_sensors",
    "validate_observation_frame",
]
