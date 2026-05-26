"""Config for the Remote Sensing Fusion Framework.

Phase 5d (2026-05-26): activated. The config now also carries a catalog of
sensor/product descriptors (sensor, product, variable, native resolution,
temporal cadence) consumed by the registry + pipeline, plus the
``retrieval_quality -> confidence`` map used when an observation frame doesn't
carry an explicit ``observation_confidence``.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

# QA mask kinds the framework understands. Each maps to a ``<kind>_flag``
# column on the observation frame (1 = masked / affected).
MASK_KINDS = ("cloud", "snow", "water")

# Compositing reducers supported by compositing.composite_window.
COMPOSITE_METHODS = ("mean", "median", "max_value", "nearest_date")

# Retrieval-quality categories, best -> worst.
RETRIEVAL_QUALITIES = ("good", "marginal", "poor")


class SensorProductDescriptor(BaseModel):
    """One sensor/product stream and the variable it observes."""

    source_sensor: str
    source_product: str
    variable: str
    native_resolution_m: float
    temporal_cadence: str = Field(default="daily")


def default_products() -> list[SensorProductDescriptor]:
    """Canonical sensor/product catalog for the RI-mocked / CONUS domains.

    A representative subset of the master-spec source list, enough to drive a
    multi-source fusion (two NDVI sensors, two soil-moisture-relevant streams).
    """
    return [
        SensorProductDescriptor(
            source_sensor="MODIS", source_product="MOD13Q1",
            variable="ndvi", native_resolution_m=250.0, temporal_cadence="16d",
        ),
        SensorProductDescriptor(
            source_sensor="Landsat", source_product="L8_SR",
            variable="ndvi", native_resolution_m=30.0, temporal_cadence="16d",
        ),
        SensorProductDescriptor(
            source_sensor="Sentinel-2", source_product="S2_L2A",
            variable="ndvi", native_resolution_m=10.0, temporal_cadence="5d",
        ),
        SensorProductDescriptor(
            source_sensor="SMAP", source_product="SPL3SMP",
            variable="soil_moisture", native_resolution_m=9000.0, temporal_cadence="daily",
        ),
        SensorProductDescriptor(
            source_sensor="MODIS", source_product="MOD10A1",
            variable="snow_cover", native_resolution_m=500.0, temporal_cadence="daily",
        ),
        SensorProductDescriptor(
            source_sensor="GRIDMET", source_product="gridmet",
            variable="precipitation", native_resolution_m=4000.0, temporal_cadence="daily",
        ),
    ]


class RemoteSensingFrameworkConfig(BaseModel):
    """Defaults for ingestion, masking, compositing, and fusion."""

    default_compositing_window: str = Field(default="8d")
    default_gap_fill_method: str = Field(default="nearest_temporal")
    default_fusion_method: str = Field(default="confidence_weighted_blend")
    cloud_mask_required: bool = Field(default=True)
    # Masks applied by the pipeline (subset of MASK_KINDS).
    active_masks: tuple[str, ...] = Field(default=("cloud", "snow", "water"))
    # retrieval_quality -> observation_confidence fallback.
    quality_confidence: dict[str, float] = Field(
        default_factory=lambda: {"good": 0.9, "marginal": 0.6, "poor": 0.3}
    )
    products: list[SensorProductDescriptor] = Field(default_factory=default_products)
    framework_version: str = Field(default="0.2.0")
