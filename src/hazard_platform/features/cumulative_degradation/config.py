"""Configuration for the Cumulative Degradation Framework.

Three degradation models + shared framework config.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


# ═══════════════════════════════════════════════════════════════════════════
# Shared framework config
# ═══════════════════════════════════════════════════════════════════════════


class DegradationHorizonConfig(BaseModel):
    """Planning horizons for remaining-life and scenario projections."""

    projection_years: list[int] = Field(
        default_factory=lambda: [5, 10, 25, 40],
        description="Years into the future for scenario projections",
    )
    threshold_exceedance_probabilities: list[float] = Field(
        default_factory=lambda: [0.10, 0.25, 0.50, 0.75, 0.90],
    )
    # Monte Carlo sample count for probabilistic estimates
    n_samples: int = Field(default=500, ge=50)
    # Coefficient of variation on rate parameters (captures material/env uncertainty)
    rate_cv: float = Field(default=0.25, ge=0.0,
        description="Coefficient of variation for degradation rate uncertainty")


class InspectionPriorityConfig(BaseModel):
    """Weights for the inspection-priority score.

    priority = w_state * damage_fraction + w_rate * rate_percentile
               + w_age * age_fraction + w_env * env_severity
    """

    w_state: float = 0.35
    w_rate: float = 0.30
    w_age: float = 0.20
    w_env: float = 0.15


# ═══════════════════════════════════════════════════════════════════════════
# Corrosion metal loss
# ═══════════════════════════════════════════════════════════════════════════


class CorrosionDegradationConfig(BaseModel):
    """Corrosion-specific degradation parameters.

    Uses a modified Feliu power-law: D(t) = A * t^n
    where A = first-year corrosion (μm) driven by environmental severity
    and n is a time exponent (typically 0.5–0.9 for atmospheric corrosion).
    """

    # First-year corrosion rate coefficients
    # A = k_base * TOW_mean * Cl_factor * T_factor
    k_base_um_per_year: float = Field(default=15.0, gt=0.0,
        description="Base first-year corrosion rate (μm) in moderate environment")
    tow_exponent: float = Field(default=0.8, gt=0.0)
    chloride_scale: float = Field(default=2.5, gt=0.0,
        description="Multiplier per unit normalized chloride loading")
    sulfur_scale: float = Field(default=0.8, ge=0.0)
    marine_amplification: float = Field(default=1.8, ge=1.0,
        description="Rate multiplier at full marine exposure")

    # Power-law time exponent
    n_exponent: float = Field(default=0.65, gt=0.0, le=1.5)

    # Failure thresholds (μm of metal loss)
    warning_threshold_um: float = Field(default=150.0, gt=0.0)
    critical_threshold_um: float = Field(default=300.0, gt=0.0)
    failure_threshold_um: float = Field(default=500.0, gt=0.0)

    # Temperature modulation (Arrhenius-like)
    temp_ref_c: float = 20.0
    temp_sensitivity: float = Field(default=0.03, ge=0.0)


class WoodDecayConfig(BaseModel):
    """Wood pole decay parameters (Leicester / Wang-Leicester model).

    Decay rate: r = k_wood * f_moisture(θ) * f_temp(T) * f_preservative(age)

    Shell loss accumulates at the groundline section (0-18" below grade).
    Failure when remaining shell thickness < critical for the pole's
    design moment capacity.
    """

    # Base decay rate (mm/year) for untreated softwood in favorable conditions
    k_base_mm_per_year: float = Field(default=3.5, gt=0.0)

    # Moisture function: bell-shaped, peaks at 40-80% (fungi need O₂)
    moisture_optimal_fraction: float = Field(default=0.6,
        description="Soil saturation fraction at peak decay rate")
    moisture_sigma: float = Field(default=0.20, gt=0.0)

    # Temperature function: peaks ~28°C, drops at extremes
    temp_optimal_c: float = Field(default=28.0)
    temp_sigma_c: float = Field(default=10.0, gt=0.0)
    temp_floor_c: float = Field(default=5.0,
        description="Below this, fungal activity ≈ 0")

    # Preservative depletion: exponential decay of treatment effectiveness
    # f_preservative(age) = 1 - retention * exp(-age / half_life)
    preservative_retention_initial: float = Field(default=0.95,
        description="Fraction of decay prevented by fresh treatment")
    preservative_half_life_years: float = Field(default=25.0, gt=0.0,
        description="Half-life of preservative retention")

    # Original pole dimensions (default class 4, Southern Pine)
    original_diameter_mm: float = Field(default=240.0, gt=0.0,
        description="Original groundline diameter (mm)")
    min_shell_thickness_mm: float = Field(default=50.0, gt=0.0,
        description="Minimum shell for structural adequacy")

    # Failure thresholds (mm of shell loss)
    warning_threshold_mm: float = Field(default=25.0, gt=0.0)
    critical_threshold_mm: float = Field(default=50.0, gt=0.0)
    failure_threshold_mm: float = Field(default=75.0, gt=0.0)

    # Soil pH effect (acidic soils accelerate preservative leaching)
    # rate_multiplier = 1 + ph_sensitivity * max(0, 7 - pH)
    ph_sensitivity: float = Field(default=0.15, ge=0.0)
    default_soil_ph: float = Field(default=6.0, ge=3.0, le=9.0)


class ThermalAgingConfig(BaseModel):
    """Thermal aging parameters for aluminum conductor + connectors.

    Two mechanisms:
    1. **Annealing** — permanent tensile strength loss when conductor
       temperature exceeds the annealing onset (typically ~90°C for AAC,
       ~120°C for ACSR). Modeled as cumulative hours above threshold.
    2. **Connector fatigue** — thermal cycling fatigues crimps and bolted
       connections. Damage accumulates per-cycle via Miner's rule.
    """

    # Annealing
    annealing_onset_c: float = Field(default=90.0,
        description="Conductor temperature above which annealing begins")
    annealing_rate_pct_per_1000h: float = Field(default=2.0, gt=0.0,
        description="% tensile strength loss per 1000 hours above onset")
    max_strength_loss_pct: float = Field(default=30.0,
        description="Asymptotic maximum strength loss")

    # Connector fatigue (Miner's rule)
    cycle_fatigue_exponent: float = Field(default=1.3, gt=0.0,
        description="Exponent on diurnal range: damage = Σ(ΔT/ΔT_ref)^m")
    delta_t_ref_c: float = Field(default=30.0, gt=0.0,
        description="Reference diurnal range for unit damage")
    cycles_to_failure: float = Field(default=15000.0, gt=0.0,
        description="Number of reference-amplitude cycles to connector failure")

    # Combined thresholds (fraction of design capacity lost)
    warning_threshold_frac: float = Field(default=0.10, gt=0.0)
    critical_threshold_frac: float = Field(default=0.25, gt=0.0)
    failure_threshold_frac: float = Field(default=0.50, gt=0.0)

    # Ambient → conductor temperature proxy
    # T_conductor ≈ T_ambient + solar_gain + I²R_gain (simplified)
    solar_gain_c: float = Field(default=15.0, ge=0.0,
        description="Approximate solar radiation contribution to conductor temp")
    load_gain_c: float = Field(default=10.0, ge=0.0,
        description="Approximate resistive heating at typical loading")


# ═══════════════════════════════════════════════════════════════════════════
# Top-level config
# ═══════════════════════════════════════════════════════════════════════════


class CumulativeDegradationConfig(BaseModel):
    """Aggregate configuration for the cumulative degradation framework."""

    horizon: DegradationHorizonConfig = Field(
        default_factory=DegradationHorizonConfig)
    inspection: InspectionPriorityConfig = Field(
        default_factory=InspectionPriorityConfig)
    corrosion: CorrosionDegradationConfig = Field(
        default_factory=CorrosionDegradationConfig)
    wood_decay: WoodDecayConfig = Field(default_factory=WoodDecayConfig)
    thermal_aging: ThermalAgingConfig = Field(
        default_factory=ThermalAgingConfig)
