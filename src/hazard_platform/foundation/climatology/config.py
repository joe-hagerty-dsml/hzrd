"""Config for the Climatology / Anomaly / Event engine."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ClimatologyFoundationConfig(BaseModel):
    """Parameters for climatology, anomaly, and event segmentation."""

    reference_period_start: str = Field(default="1991-01-01")
    reference_period_end: str = Field(default="2020-12-31")
    percentile_bins: list[float] = Field(default_factory=lambda: [0.5, 0.9, 0.95, 0.99])
    event_gap_tolerance_days: int = Field(
        default=1,
        description="Max zero-run length allowed inside a single event.",
    )
    # TODO: extend per variable in Phase B2.
