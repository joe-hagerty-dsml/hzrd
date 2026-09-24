"""Configuration for the Drought hazard model."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ValidationConfig(BaseModel):
    """Input range guards before any physics is applied."""

    temp_min_c: float = -60.0
    temp_max_c: float = 60.0
    precip_max_mm: float = 500.0
    radiation_max_wm2: float = 1500.0
    rh_min_pct: float = 0.0
    rh_max_pct: float = 100.0


class ETConfig(BaseModel):
    """Reference-ET parameters consumed by foundation Hargreaves.

    The hazard does not override the foundation kernel's hardcoded
    Hargreaves coefficient (0.0023) or exponent (0.5). The only knob is
    the default ``ra_mj_m2_day`` used when no extraterrestrial-radiation
    column is present in the support frame.
    """

    default_ra_mj_m2_day: float = 25.0


class CWDConfig(BaseModel):
    """Climatic Water Deficit window aggregation."""

    short_window_days: int = 30
    medium_window_days: int = 90
    long_window_days: int = 180
    annual_window_days: int = 365


class SPEIConfig(BaseModel):
    """SPEI-style standardized P-PET anomaly windows.

    SPEI is z-score of the windowed deficit (``D_k = sum(P - PET, k)``)
    against a per-cell, per-calendar-month climatology computed from the
    input series itself. ``min_obs_for_std`` matches the convention in
    the other hazards' local climatology blocks.
    """

    short_window_days: int = 90
    long_window_days: int = 365
    min_obs_for_std: int = 2


class PersistenceConfig(BaseModel):
    """Soil-dryness persistence window."""

    window_days: int = 30


class ShrinkSwellConfig(BaseModel):
    """Clay shrink-swell static susceptibility thresholds."""

    clay_threshold: float = 0.18
    clay_scale: float = 0.45


class DesiccationConfig(BaseModel):
    """Weights of the desiccation-favorability composite (Section 7)."""

    w_cwd: float = 0.45
    w_dryness: float = 0.35
    w_precip_deficit: float = 0.20


class ChronicConfig(BaseModel):
    """Chronic drought functional exponent."""

    kappa: float = Field(default=1.5, gt=0.0)


class HazardIndexConfig(BaseModel):
    """Composite drought hazard index weights + sigmoid."""

    w_cwd_medium: float = 0.25
    w_spei_long: float = 0.20
    w_dryness_persistence: float = 0.20
    w_chronic: float = 0.15
    w_shrink_swell: float = 0.20
    sigmoid_scale: float = Field(default=6.0, gt=0.0)
    sigmoid_center: float = 0.5


class ClimatologyConfig(BaseModel):
    """Monthly climatology + anomaly parameters (local to the hazard)."""

    min_obs_for_std: int = Field(default=2, ge=1)


class ClippingConfig(BaseModel):
    """Output clipping bounds."""

    spei_min: float = -5.0
    spei_max: float = 5.0
    index_min: float = 0.0
    index_max: float = 1.0


class ExecutionConfig(BaseModel):
    """Panel batching. Affects run time and peak memory, never results.

    Cells sharing a date axis are processed as one ``(n_cells, n_days)``
    panel instead of one at a time. See
    :mod:`foundation.temporal.panels` for the mechanism and
    ``flood.config.ExecutionConfig`` for the measurements behind the
    1024 default -- throughput peaks in the middle, because larger
    panels stop being cache-resident.
    """

    max_cells_per_panel: int = Field(default=1024, ge=1)


class DroughtHazardModelConfig(BaseModel):
    """Top-level Drought model configuration."""

    model_version: str = "1.0.0"
    config_version: str = "1.0.0"

    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    et: ETConfig = Field(default_factory=ETConfig)
    cwd: CWDConfig = Field(default_factory=CWDConfig)
    spei: SPEIConfig = Field(default_factory=SPEIConfig)
    persistence: PersistenceConfig = Field(default_factory=PersistenceConfig)
    shrink_swell: ShrinkSwellConfig = Field(default_factory=ShrinkSwellConfig)
    desiccation: DesiccationConfig = Field(default_factory=DesiccationConfig)
    chronic: ChronicConfig = Field(default_factory=ChronicConfig)
    hazard_index: HazardIndexConfig = Field(default_factory=HazardIndexConfig)
    climatology: ClimatologyConfig = Field(default_factory=ClimatologyConfig)
    clipping: ClippingConfig = Field(default_factory=ClippingConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
