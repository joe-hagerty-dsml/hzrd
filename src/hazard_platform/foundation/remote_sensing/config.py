"""Config for the Remote Sensing Fusion Framework (skeleton)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class RemoteSensingFrameworkConfig(BaseModel):
    """Defaults for ingestion, masking, compositing, and fusion."""

    default_compositing_window: str = Field(default="8d")
    default_gap_fill_method: str = Field(default="nearest_temporal")
    default_fusion_method: str = Field(default="confidence_weighted_blend")
    cloud_mask_required: bool = Field(default=True)
    framework_version: str = Field(default="0.1.0-skeleton")
