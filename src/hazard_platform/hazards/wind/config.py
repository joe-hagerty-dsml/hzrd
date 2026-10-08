"""Configuration for the wind loading hazard model."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class TerrainAdjustmentConfig(BaseModel):
    """Terrain and roughness adjustment parameters (Section 3)."""

    z_ref_m: float = Field(default=10.0, gt=0, description="Reference height in meters")
    beta: float = Field(default=0.15, ge=0.1, le=0.3, description="Roughness exponent")
    gamma: float = Field(default=0.5, gt=0, description="Slope amplification coefficient")
    z0_min: float = Field(default=0.0001, gt=0)
    z0_max: float = Field(default=2.0, gt=0)
    f_s_max: float = Field(default=2.0, description="Max slope factor")
    f_e_min: float = Field(default=0.5, description="Min exposure factor")
    f_e_max: float = Field(default=3.0, description="Max exposure factor")


class CoastalAmplificationConfig(BaseModel):
    """Coastal amplification parameters (Section 4)."""

    alpha: float = Field(default=0.3, gt=0, description="Coastal amplification coefficient")
    lambda_decay: float = Field(default=0.1, gt=0, description="Marine exposure decay rate")
    f_c_min: float = Field(default=1.0)
    f_c_max: float = Field(default=1.5)


class GustConfig(BaseModel):
    """Gust model parameters (Section 5)."""

    g_min: float = Field(default=1.1, gt=1.0)
    g_max: float = Field(default=2.0, gt=1.0)


class DynamicPressureConfig(BaseModel):
    """Dynamic pressure parameters (Section 6)."""

    rho_kg_m3: float = Field(default=1.225, gt=0, description="Air density")


class TemporalWindowConfig(BaseModel):
    """Temporal operator window sizes (Section 8)."""

    windows_days: list[int] = Field(
        default_factory=lambda: [3, 7, 30, 90, 365],
        description="Rolling window sizes in days",
    )


class ExtremeEventConfig(BaseModel):
    """Extreme event thresholds (Section 9)."""

    t1_mps: float = Field(default=25.0, gt=0, description="Threshold 1 wind speed m/s")
    t2_mps: float = Field(default=35.0, gt=0, description="Threshold 2 wind speed m/s")

    @model_validator(mode="after")
    def validate_thresholds(self) -> ExtremeEventConfig:
        """Ensure t1 < t2."""
        if self.t1_mps >= self.t2_mps:
            raise ValueError(f"t1 ({self.t1_mps}) must be < t2 ({self.t2_mps})")
        return self


class SmoothingModelConfig(BaseModel):
    """Spatial smoothing parameters (Section 11)."""

    sigma_m: float = Field(default=500.0, gt=0, description="Gaussian kernel bandwidth")
    min_neighbors: int = Field(default=2, ge=1)
    self_weight: float = Field(default=0.5, ge=0, le=1)


class ClimatologyConfig(BaseModel):
    """Climatology parameters (Section 12)."""

    baseline_years: int = Field(default=30, ge=1)
    percentiles: list[int] = Field(default_factory=lambda: [50, 75, 90, 95, 99])


class FatigueConfig(BaseModel):
    """Fatigue functional parameters (Section 15)."""

    kappa: float = Field(default=2.0, ge=1.5, le=3.0, description="Fatigue exponent")


class HazardIndexConfig(BaseModel):
    """Hazard index weights (Section 16).

    **Refitting these weights does not help, measured.**
    ``examples/fit_composite_weights.py`` fits them to NOAA Storm Events with
    blocked cross-validation, against the bar that matters: the best SINGLE
    predictor available, counting the shipped index, every baseline and every
    individual component. Scoring a refit against the hand-chosen weights is
    the comfortable comparison and says nothing - a refit almost always wins
    that one.

    Over 637 events on 94 counties, 2012-2020: the shipped index scores 0.846
    by state, a refit reaches 0.873, and raw ``wind_speed_max`` scores
    **0.919**. The refit still loses by 0.047. A composite that cannot beat
    the wind speed it is computed from is not earning its five terms on this
    label - though note the label is a human report of wind DAMAGE, which
    tracks gust magnitude closely, so it may simply be the wrong outcome for
    a cumulative-exposure index to be judged on.

    Nothing was shipped. Two cautions for anyone re-running it. The fitted
    weights come out close to uniform at the default ridge and that is a
    regularisation artefact, not evidence the terms are equally informative:
    a rare-event log loss is tiny, so the penalty dominates. Unregularised
    they differentiate sharply and the across-fold spread blows up, i.e. they
    are then fitted to the folds. And the verdict is unchanged across three
    orders of magnitude of ridge, which is what makes this a robust null
    rather than an artefact.
    """

    a_pressure: float = Field(default=0.30, description="Dynamic pressure weight")
    b_exceedance: float = Field(default=0.20, description="Extreme exceedance weight")
    c_variability: float = Field(default=0.15, description="Variability weight")
    d_cumulative: float = Field(default=0.20, description="Cumulative exposure weight")
    e_fatigue: float = Field(default=0.15, description="Fatigue weight")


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


class WindHazardModelConfig(BaseModel):
    """Complete wind loading hazard model configuration."""

    model_version: str = "1.0.0"
    terrain: TerrainAdjustmentConfig = Field(default_factory=TerrainAdjustmentConfig)
    coastal: CoastalAmplificationConfig = Field(default_factory=CoastalAmplificationConfig)
    gust: GustConfig = Field(default_factory=GustConfig)
    pressure: DynamicPressureConfig = Field(default_factory=DynamicPressureConfig)
    temporal: TemporalWindowConfig = Field(default_factory=TemporalWindowConfig)
    extreme: ExtremeEventConfig = Field(default_factory=ExtremeEventConfig)
    smoothing: SmoothingModelConfig = Field(default_factory=SmoothingModelConfig)
    climatology: ClimatologyConfig = Field(default_factory=ClimatologyConfig)
    fatigue: FatigueConfig = Field(default_factory=FatigueConfig)
    hazard_index: HazardIndexConfig = Field(default_factory=HazardIndexConfig)
    outlier_percentile_low: float = Field(default=1.0, ge=0, le=50)
    outlier_percentile_high: float = Field(default=99.0, ge=50, le=100)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
