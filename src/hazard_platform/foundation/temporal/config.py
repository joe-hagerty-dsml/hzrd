"""Config for the Temporal State and Memory Framework."""

from __future__ import annotations

from pydantic import BaseModel, Field


class TemporalFrameworkConfig(BaseModel):
    """Default rolling windows and lag offsets advertised by the framework.

    Engines may override per-use-case; these defaults exist so every consumer
    of the framework computes the same standard windows when no override is
    supplied (e.g., 7-day antecedent precipitation always means the same 7
    days).
    """

    rolling_windows_hours: list[int] = Field(
        default_factory=lambda: [1, 3, 6, 12, 24, 48, 72]
    )
    rolling_windows_days: list[int] = Field(
        default_factory=lambda: [1, 3, 7, 14, 30, 60, 90, 180, 365]
    )
    standard_lags_days: list[int] = Field(
        default_factory=lambda: [1, 3, 7, 30]
    )
    framework_version: str = Field(default="0.1.0")
