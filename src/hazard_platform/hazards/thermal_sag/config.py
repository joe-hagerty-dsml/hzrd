"""Configuration for the Thermal Sag Support hazard model.

Thresholds that belong to shared physics live in ``configs/foundation/``
and reach this model through the foundation kernels; only thermal-sag
parameters are declared here.

**Calibration status.** The heat-balance structure is IEEE-738 *shaped* and
the physical constants in it (Stefan-Boltzmann, the aluminium expansion and
resistance coefficients) are real. What is NOT calibrated is the convection
coefficient pair and the assumed electrical loading: together they set the
absolute conductor temperature, and sag follows it directly. So
``conductor_temperature_c`` and ``sag_m`` are physically-shaped estimates,
not a substitute for a real thermal rating. In particular the default
current is a fleet-typical placeholder - a per-circuit loading profile is
the single biggest improvement available to this model.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ValidationConfig(BaseModel):
    """Physical plausibility bounds on the raw inputs."""

    temp_min_c: float = -60.0
    temp_max_c: float = 60.0
    wind_max_mps: float = 90.0
    radiation_max_wm2: float = 1400.0


class HeatBalanceConfig(BaseModel):
    """Convective, radiative and solar terms, IEEE 738 shaped.

    ``forced_exponent`` below 1 is the load-bearing detail: because
    ``U ** 0.6`` rises fastest near zero, the first metre per second of wind
    removes far more heat than the sixth. The dangerous regime is therefore
    *near-calm*, and the hottest air temperature of a year is routinely not
    the worst sag day.

    Convection and radiation are combined by MAXIMUM, not sum, following
    IEEE 738 - the two mechanisms do not superpose and the stronger governs.
    """

    natural_coefficient: float = Field(default=3.6, gt=0)
    forced_coefficient: float = Field(default=2.1, gt=0)
    forced_exponent: float = Field(default=0.6, gt=0)
    emissivity: float = Field(default=0.5, gt=0, le=1.0)
    absorptivity: float = Field(default=0.5, gt=0, le=1.0)
    # A parallel wind still cools, just far less than a crosswind - which is
    # why two identical circuits in the same weather can run tens of degrees
    # apart on orientation alone.
    parallel_wind_floor: float = Field(default=0.35, ge=0, le=1.0)
    # Fixed iteration count rather than a convergence test, so cost is
    # deterministic and identical for every cell. The residual is emitted so
    # a caller can verify instead of assuming.
    solve_iterations: int = Field(default=30, ge=1)
    solve_relaxation: float = Field(default=0.5, gt=0, le=1.0)
    max_rise_c: float = Field(default=120.0, gt=0)
    default_radiation_wm2: float = Field(default=600.0, ge=0)
    default_line_bearing_deg: float = 90.0


class ConductorConfig(BaseModel):
    """Conductor electrical and thermal properties.

    ``default_current_a`` is a fleet-typical placeholder. Loading is the
    input this model is most sensitive to after wind, so a real per-circuit
    profile is the biggest available improvement.
    """

    default_diameter_m: float = Field(default=0.028, gt=0)
    default_current_a: float = Field(default=500.0, ge=0)
    resistance_ohm_per_m_at_20c: float = Field(default=7.0e-5, gt=0)
    resistance_temperature_coefficient: float = Field(default=0.004, ge=0)
    expansion_coefficient_per_c: float = Field(default=2.3e-5, gt=0)
    reference_temp_c: float = 20.0


class GeometryConfig(BaseModel):
    """Span geometry, which is what turns temperature into a violation.

    Sag scales with span **length**, so the same conductor temperature adds
    centimetres on a 100 m span and most of a metre on a 400 m one. Two
    cells in identical weather rank differently on geometry alone, which is
    why the model carries these rather than stopping at temperature.
    """

    # Span and attachment height must be set as a PAIR. A 250 m span sags
    # ~6.25 m cold and ~8.6 m hot, so a 12 m attachment would be violating
    # before any heating - not a buildable configuration. 18 m leaves the
    # default span comfortably clear, which is realistic: most spans are
    # fine, and the hazard exists to find the long or low ones.
    default_span_m: float = Field(default=250.0, gt=0)
    default_attachment_height_m: float = Field(default=18.0, gt=0)
    default_design_clearance_m: float = Field(default=7.0, gt=0)
    reference_sag_fraction: float = Field(default=0.025, gt=0)
    violation_scale_m: float = Field(default=0.5, gt=0)
    sag_exceedance_threshold_m: float = Field(default=0.5, ge=0)
    exceedance_window_days: int = Field(default=30, ge=2)


class FavorabilityConfig(BaseModel):
    """Daily sag-favorability weights."""

    w_rise: float = Field(default=0.45, ge=0)
    w_calm: float = Field(default=0.35, ge=0)
    w_solar: float = Field(default=0.20, ge=0)
    calm_reference_mps: float = Field(default=2.0, gt=0)
    rise_reference_c: float = Field(default=60.0, gt=0)
    solar_reference_wm2: float = Field(default=1000.0, gt=0)


class ChronicConfig(BaseModel):
    """Chronic accumulation functional."""

    kappa: float = Field(default=1.5, gt=0)


class HazardIndexConfig(BaseModel):
    """Composite hazard-index weights and logistic shape.

    Violation risk carries the most weight - it is the operational question
    - with raw sag kept separate because a span can sag hard and still be
    comfortably clear if it was built high.
    """

    c1_violation: float = Field(default=0.32, ge=0)
    c2_favorability: float = Field(default=0.18, ge=0)
    #: UNCHANGED when the chronic and anomaly terms were zeroed. The
    #: index divides by the weight TOTAL, so removing a term already
    #: renormalises the rest proportionally and preserves the relative
    #: balance the model declared. An earlier version of this change
    #: bumped this weight to absorb the freed amount, which was
    #: gratuitous hand-weighting: it altered the relative balance for
    #: no reason and had no justification beyond keeping a sum at 1.0.
    c3_sag: float = Field(default=0.18, ge=0)
    c4_exceedance: float = Field(default=0.14, ge=0)
    #: ZEROED, structurally: ``chronic_sag_functional`` is an unbounded
    #: running cumsum, monotone in the length of the record, with no fixed
    #: reference to divide by. Min-max hid that by rescaling per run.
    c5_chronic: float = Field(default=0.0, ge=0)
    #: ZEROED: an anomaly is a value minus its own climatology, so a
    #: permanently severe cell scores zero while a mild cell having a
    #: less-mild day scores positive - measured, the term inverted every
    #: ordering claim in all three hazards tested for it.
    c6_anomaly: float = Field(default=0.0, ge=0)
    sigmoid_scale: float = Field(default=0.18, gt=0)
    sigmoid_center: float = Field(default=0.40)


class ClimatologyConfig(BaseModel):
    """Monthly climatology + anomaly parameters."""

    min_obs_for_std: int = Field(default=2, ge=1)


class ClippingConfig(BaseModel):
    """Output clipping bounds."""

    index_min: float = 0.0
    index_max: float = 1.0


class ExecutionConfig(BaseModel):
    """Panel batching. Affects run time and peak memory, never results.

    Cells sharing a date axis are processed as one ``(n_cells, n_days)``
    panel instead of one at a time. See
    :mod:`foundation.temporal.panels` for the mechanism and
    ``flood.config.ExecutionConfig`` for the measurements behind the
    1024 default.

    This hazard has no sequential-in-time recursion. The heat balance is
    implicit and iterated, but that is an *inner* solve at each timestep, so
    it stays fully vectorized across the panel and the pipeline has no day
    loop.
    """

    max_cells_per_panel: int = Field(default=1024, ge=1)


class ThermalSagHazardModelConfig(BaseModel):
    """Top-level Thermal Sag Support model configuration."""

    model_version: str = "1.0.0"
    config_version: str = "1.0"
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    heat_balance: HeatBalanceConfig = Field(default_factory=HeatBalanceConfig)
    conductor: ConductorConfig = Field(default_factory=ConductorConfig)
    geometry: GeometryConfig = Field(default_factory=GeometryConfig)
    favorability: FavorabilityConfig = Field(default_factory=FavorabilityConfig)
    chronic: ChronicConfig = Field(default_factory=ChronicConfig)
    hazard_index: HazardIndexConfig = Field(default_factory=HazardIndexConfig)
    climatology: ClimatologyConfig = Field(default_factory=ClimatologyConfig)
    clipping: ClippingConfig = Field(default_factory=ClippingConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
