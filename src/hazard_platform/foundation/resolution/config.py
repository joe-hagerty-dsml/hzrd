"""Config for the Multi-Scale Resolution Framework.

Phase 5c (2026-05-26): activated. The config now also carries a catalog of
source descriptors (native resolution, temporal cadence, CRS, resampling
rule, conservation rule) that the registry and pipeline consume to emit the
``foundation.resolution_registry`` table.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

# Resampling methods this framework can apply when moving a variable between
# resolutions. Continuous fields use nearest/bilinear/lapse_rate; categorical
# fields use modal. topographic / terrain_exposure correction need a real
# high-resolution source wired in and are documented TODOs in downscaling.py.
CONTINUOUS_METHODS = ("nearest", "bilinear", "lapse_rate")
CATEGORICAL_METHODS = ("modal",)

# Conservation rules: "extensive" quantities (precip totals, fluxes) must be
# mass-conserved on aggregation/apportionment; "intensive" quantities
# (temperature, RH) are not summed and use point/area means.
CONSERVATION_RULES = ("extensive", "intensive")


class SourceDescriptor(BaseModel):
    """Native resolution + resampling contract for one input source."""

    source_name: str
    native_resolution_m: float
    temporal_cadence: str = Field(default="daily")
    source_crs: str = Field(default="EPSG:4326")
    resampling_method: str = Field(default="bilinear")
    conservation_rule: str = Field(default="intensive")


def default_sources() -> list[SourceDescriptor]:
    """Canonical source catalog for the RI-mocked / CONUS domains.

    Mirrors the silver-side inputs the platform ingests today. Heavyweight
    sources (SSURGO polygons, high-res DEM) are registered here so the
    registry table is populated even before their pipelines are wired in.
    """
    return [
        SourceDescriptor(
            source_name="gridmet",
            native_resolution_m=4000.0,
            temporal_cadence="daily",
            resampling_method="bilinear",
            conservation_rule="intensive",
        ),
        SourceDescriptor(
            source_name="gridmet_precip",
            native_resolution_m=4000.0,
            temporal_cadence="daily",
            resampling_method="bilinear",
            conservation_rule="extensive",
        ),
        SourceDescriptor(
            source_name="prism",
            native_resolution_m=800.0,
            temporal_cadence="daily",
            resampling_method="bilinear",
            conservation_rule="intensive",
        ),
        SourceDescriptor(
            source_name="dem",
            native_resolution_m=10.0,
            temporal_cadence="static",
            resampling_method="bilinear",
            conservation_rule="intensive",
        ),
        SourceDescriptor(
            source_name="nlcd",
            native_resolution_m=30.0,
            temporal_cadence="static",
            resampling_method="modal",
            conservation_rule="intensive",
        ),
        SourceDescriptor(
            source_name="ssurgo",
            native_resolution_m=30.0,
            temporal_cadence="static",
            resampling_method="modal",
            conservation_rule="intensive",
        ),
    ]


class ResolutionFrameworkConfig(BaseModel):
    """Resolution defaults and per-source resampling rules."""

    canonical_met_resolution_m: int = Field(default=4000)
    canonical_hex_resolution_m: int = Field(default=70)
    default_continuous_method: str = Field(default="bilinear")
    default_categorical_method: str = Field(default="modal")
    enforce_mass_conservation: bool = Field(default=True)
    # Relative tolerance for the mass-conservation check on extensive vars.
    conservation_tolerance: float = Field(default=1e-6)
    sources: list[SourceDescriptor] = Field(default_factory=default_sources)
    framework_version: str = Field(default="0.2.0")
