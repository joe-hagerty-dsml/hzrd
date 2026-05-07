"""Config for the Forecast Translation engine."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ForecastMode = Literal[
    "historical", "short_term", "medium_term", "long_term"
]


class ForecastFoundationConfig(BaseModel):
    """Parameters for forecast horizon alignment and state initialization."""

    mode: ForecastMode = Field(default="historical")
    short_term_max_hours: int = Field(default=72)
    medium_term_max_hours: int = Field(default=336)  # 14 days
    long_term_max_hours: int = Field(default=8760)   # 1 year
    ensemble_members_expected: int | None = None
    default_qc_group: str = Field(
        default="overall",
        description="Group label assigned to rows lacking an explicit qc_group.",
    )
    model_version: str = Field(default="0.1.0")
    config_version: str = Field(default="0.1.0")
