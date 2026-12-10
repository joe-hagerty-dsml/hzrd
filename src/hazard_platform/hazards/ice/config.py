"""Configuration for the ice accretion hazard model."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ValidationConfig(BaseModel):
    """Input data quality bounds."""

    temp_min_c: float = Field(default=-60.0)
    temp_max_c: float = Field(default=60.0)
    precip_max_mm: float = Field(default=300.0, gt=0)
    wind_max_mps: float = Field(default=60.0, gt=0)


class FreezingOpportunityConfig(BaseModel):
    """Freezing opportunity parameters (Section 3)."""

    t0_c: float = Field(default=0.0, description="Center of near-freeze Gaussian")
    sigma_c: float = Field(default=2.5, gt=0, description="Width of near-freeze Gaussian")
    cross_boost: float = Field(default=0.2, ge=0, description="Boost when Tmin < 0")
    straddle_boost: float = Field(default=0.15, ge=0, description="Boost when diurnal straddles 0")


class PhasePartitionConfig(BaseModel):
    """Liquid-equivalent phase partition parameters (Section 5).

    THE FREEZING-RAIN WINDOW IS NOT HERE. ``freezing_rain_min_c`` and
    ``freezing_rain_max_c`` lived on this model and nothing in the
    hazard pipeline read them - it passes only the three fields below -
    while the window that does the work is
    :class:`features.ice_support.config.PhasePartitionConfig`, read by
    ``liquid_equivalent_builder``. Both copies carried -3.0 and 1.0, so
    the duplicate looked authoritative and tuning it did nothing.

    Found by sweeping it: the config-sensitivity harness measured both
    at exactly 0.0 % span and the frame diff showed them moving NO
    column at all, which is the signature of a field nothing reads.
    """

    rain_threshold_c: float = Field(default=2.0)
    snow_threshold_c: float = Field(default=-2.0)
    snow_water_ratio: float = Field(default=0.1, gt=0, le=1.0)


class WetnessRetentionConfig(BaseModel):
    """Wetness retention parameters (Section 6).

    ``kernels.wetness_retention`` takes an RH threshold and nothing
    else, so the ``temp_sigma_c`` this model used to declare was dead in
    the same way as the phase window above.
    """

    rh_threshold_pct: float = Field(default=70.0, ge=0, le=100)


class IcingEfficiencyConfig(BaseModel):
    """Icing efficiency parameters (Section 7).

    THE TEMPERATURE GAUSSIAN IS NOT HERE either. ``optimal_temp_c`` and
    ``temp_sigma_c`` are read by ``icing_efficiency_builder`` off
    :class:`features.ice_support.config.IcingEfficiencyConfig`; the
    hazard's own ``icing_efficiency`` kernel is a function of freezing
    opportunity, humidity and wind only. The duplicates here were set in
    ``configs/hazards/ice_model.yaml`` to the same -1.0 and 2.0, which
    is exactly how a dead knob survives review.
    """

    rh_threshold_pct: float = Field(default=70.0, ge=0, le=100)
    wind_optimal_mps: float = Field(default=5.0, ge=0)
    wind_max_mps: float = Field(default=20.0, gt=0)


class AccretionConfig(BaseModel):
    """Absolute ice accretion (Jones model), in physical units.

    Separate from the dimensionless ``BaselineConfig`` on purpose: the baseline
    feeds the composite index, this feeds an ice load in kg/m that can be
    compared against a design value or a measured accretion.
    """

    #: Hours the day's freezing precipitation is spread over. Daily forcing
    #: cannot resolve this; see foundation.accretion. Longer durations accrete
    #: MORE for a fixed depth (liquid water content is sublinear in rate), and
    #: the whole 1-24 h range spans only about a factor of 1.5.
    accretion_hours: float = Field(default=12.0, gt=0)
    #: Fleet-typical ACSR conductor. An asset attribute standing in for a
    #: registry that is not wired yet, so the LOAD is only as real as this is;
    #: radial thickness does not depend on it.
    conductor_diameter_mm: float = Field(default=28.0, gt=0)
    #: Degree-day ablation. Thermal only - mechanical shedding is what the
    #: Snow Shedding and Line Slap models handle - so this overestimates how
    #: long a deposit persists.
    melt_mm_per_degree_day: float = Field(default=1.5, ge=0)
    melt_threshold_c: float = Field(default=0.0)


class BaselineConfig(BaseModel):
    """Icing baseline favorability weights (Section 8)."""

    w_precip: float = Field(default=0.40, ge=0, le=1.0)
    w_retention: float = Field(default=0.25, ge=0, le=1.0)
    w_efficiency: float = Field(default=0.35, ge=0, le=1.0)


class TemporalConfig(BaseModel):
    """Temporal operator parameters (Section 9)."""

    rolling_windows_days: list[int] = Field(
        default_factory=lambda: [3, 7, 30, 90],
    )
    exceedance_threshold: float = Field(default=0.3, ge=0, le=1.0)


class ClimatologyConfig(BaseModel):
    """Climatology parameters (Section 10)."""

    percentiles: list[int] = Field(
        default_factory=lambda: [50, 75, 90, 95, 99],
    )


class ChronicConfig(BaseModel):
    """Chronic icing functional parameters (Section 12)."""

    kappa: float = Field(default=1.5, gt=0)


class HazardIndexConfig(BaseModel):
    """Hazard index component weights (Section 13)."""

    #: THE JONES-1998 RADIAL ICE THICKNESS NOW CARRIES THE WHOLE WEIGHT.
    #: The six blended terms are zeroed rather than deleted - they remain
    #: correct descriptions of the icing process and are still emitted.
    #:
    #: Measured on 163,440 county-days over 120 counties and 63 ice-storm
    #: events: ``radial_ice_mm`` alone scores **0.9188** where the six-term
    #: blend scores **0.7548**. The composite was discarding 0.164 of AUC
    #: from its own best physics - the fourth instance of that pattern
    #: here, after wind, soil and snow.
    #:
    #: WHAT THIS DOES NOT ACHIEVE, stated plainly. A two-line
    #: ``cold_and_wet`` baseline still scores 0.9337 pooled and 0.9399
    #: out-of-fold against radial ice's 0.9188 and 0.9268 - so ice gains
    #: 0.164 and remains roughly 0.013 behind its trivial rival, which is
    #: inside the noise at 63 events and probably not resolvable on this
    #: footprint.
    #:
    #: The temperature gate was investigated and is NOT the problem, unlike
    #: snow's. ``freezing_opportunity`` already uses sigma 2.5 plus a
    #: straddle boost for ``t_min < 0 < t_max``, which is the physically
    #: right freezing-rain discriminator from surface data. An out-of-fold
    #: scan of the band width chose 2.5, 3.0 and 4.0 in different folds -
    #: unstable - and did not beat the baseline, so tuning it would be
    #: selecting noise.
    #:
    #: The real limit is the forcing, as this hazard's validation note
    #: already recorded: freezing rain requires a warm layer ALOFT, and
    #: surface meteorology cannot see one. A sounding-based or
    #: reanalysis-based profile is what would lift this further.
    d0_radial: float = Field(
        default=1.00, description="Jones-1998 radial ice thickness weight",
    )
    d1_precip: float = Field(default=0.0, description="Near-freezing precip weight")
    d2_retention: float = Field(default=0.0, description="Wetness retention weight")
    d3_efficiency: float = Field(default=0.0, description="Icing efficiency weight")
    d4_cumulative: float = Field(default=0.0, description="Cumulative exposure weight")
    d5_chronic: float = Field(default=0.0, description="Chronic functional weight")
    d6_anomaly: float = Field(default=0.0, description="Anomaly weight")
    sigmoid_scale: float = Field(default=6.0, gt=0)
    sigmoid_center: float = Field(default=0.5)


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


class NormalisationConfig(BaseModel):
    """Fixed reference for the index (replaces per-run min-max).

    THE REFERENCE IS A DESIGN RADIAL ICE THICKNESS. ASCE 7 and ASCE 74 map
    design ice loads for transmission structures at roughly 0.25 to 1.5
    inches of radial glaze for a 500-year mean recurrence interval, the
    scale ``foundation.accretion`` already cites ASCE 74 for. The reference
    sits at the SEVERE end of that band and above it - see the field below
    for why the first choice of 25 mm was wrong.

    The index then reads as a fraction of design ice, comparable between
    places and between runs - which min-max against the run's extremes is
    not. See :func:`foundation.numerics.kernels.normalize_to_reference`.
    """

    #: 50 mm, not the 25 mm first chosen. ASCE 7's mapped 500-year glaze
    #: reaches about 38 mm (1.5 in) in its upper bands and severe storms
    #: exceed that - the 1998 Quebec event produced 75-100 mm. 50 mm is
    #: therefore a defensible severe-design level AND, measured, it sits
    #: above the 48.18 mm maximum in the validation sample.
    #:
    #: That second property is why the number moved. At 25 mm the cap bound
    #: on the 13 most extreme icing days of 54,480, tying exactly the days
    #: the label is about, and average precision fell from 0.0181 to 0.0138
    #: while AUC did not move at all. 13 rows is 0.02 % of the sample, far
    #: under any fractional warning threshold - which is why the cap guard
    #: now triggers on ANY binding rather than on a fraction.
    radial_ice_reference_mm: float = Field(
        default=50.0, gt=0,
        description="severe-design radial glaze, mm (ASCE 7 upper band +)",
    )


class IceHazardModelConfig(BaseModel):
    """Complete ice accretion hazard model configuration."""

    model_version: str = "1.0.0"
    normalisation: NormalisationConfig = Field(default_factory=NormalisationConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    freezing: FreezingOpportunityConfig = Field(default_factory=FreezingOpportunityConfig)
    phase: PhasePartitionConfig = Field(default_factory=PhasePartitionConfig)
    wetness: WetnessRetentionConfig = Field(default_factory=WetnessRetentionConfig)
    efficiency: IcingEfficiencyConfig = Field(default_factory=IcingEfficiencyConfig)
    baseline: BaselineConfig = Field(default_factory=BaselineConfig)
    accretion: AccretionConfig = Field(default_factory=AccretionConfig)
    temporal: TemporalConfig = Field(default_factory=TemporalConfig)
    climatology: ClimatologyConfig = Field(default_factory=ClimatologyConfig)
    chronic: ChronicConfig = Field(default_factory=ChronicConfig)
    hazard_index: HazardIndexConfig = Field(default_factory=HazardIndexConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
