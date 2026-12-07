"""Configuration for the Galloping Support hazard model.

Thresholds that belong to shared physics live in ``configs/foundation/``
and reach this model through the foundation kernels; only galloping
parameters are declared here.

**Calibration status.** The *structure* is literature-anchored - the Den
Hartog criterion, the glaze-versus-rime temperature dependence, the
requirement for a crosswind in a band, amplitude scaling with span. The
*numbers* are not fitted: ``IceShapeConfig.lift_slope_gain`` and
``thickness_symmetry_scale`` set where the instability peaks in ice load,
and ``AmplitudeConfig.amplitude_coefficient`` sets metres of motion. Read
the outputs as a relative ranking of galloping-prone cells and days, not as
a predicted amplitude or event probability.

One input dominates everything: the ice-load proxy. The model consumes the
Ice hazard's accumulated icing exposure, which is itself an index rather
than a measured radial ice thickness, so the *position* of a cell on the
non-monotonic ice-load curve is the least certain thing here.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ValidationConfig(BaseModel):
    """Physical plausibility bounds on the raw inputs."""

    temp_min_c: float = -60.0
    temp_max_c: float = 40.0
    wind_max_mps: float = 90.0


class IceShapeConfig(BaseModel):
    """Deposit shape, and the Den Hartog stability margin.

    This is where the model's central claim lives: galloping is an ice
    *shape* problem, not an ice *mass* problem.

    ``glaze_temp_c`` centres the eccentricity on wet-growth conditions. Near
    0 C the deposit runs and freezes as a thin windward crescent - a crude
    aerofoil. Well below freezing it rimes up as a thick, nearly symmetric
    sleeve and stays close to the stable circular section.

    ``thickness_symmetry_scale`` is what makes the instability
    NON-MONOTONIC in ice load: enough ice is needed to deform the section,
    but a very thick deposit tends back toward symmetry and loses the lift
    slope. So the margin is most negative at moderate ice, and a heavy rime
    load can be safer than a light glaze one.
    """

    glaze_temp_c: float = -1.0
    glaze_sigma_c: float = Field(default=3.0, gt=0)
    eccentricity_wind_reference_mps: float = Field(default=5.0, gt=0)
    lift_slope_gain: float = Field(default=6.0, gt=0)
    drag_coefficient: float = Field(default=1.0, gt=0)
    load_reference: float = Field(default=1.0, gt=0)
    thickness_symmetry_scale: float = Field(default=2.0, gt=0)
    instability_scale: float = Field(default=0.4, gt=0)
    # Below this accumulated icing there is effectively no deposit to
    # deform the section, so onset is gated off entirely.
    ice_presence_reference: float = Field(default=0.5, gt=0)


class WindConfig(BaseModel):
    """Crosswind excitation window.

    Sits deliberately HIGHER than the aeolian band in
    ``hazards.wind_fatigue``: galloping needs real wind, and the two
    ice-free and ice-bearing wind hazards therefore do not co-locate.
    """

    low_mps: float = Field(default=5.0, ge=0)
    high_mps: float = Field(default=20.0, gt=0)
    edge_sigma_mps: float = Field(default=4.0, gt=0)
    shelter_weight: float = Field(default=0.4, ge=0, le=1.0)
    default_wind_exposure: float = Field(default=0.5, ge=0, le=1.0)
    default_line_bearing_deg: float = 90.0


class AmplitudeConfig(BaseModel):
    """Amplitude scaling and phase-contact geometry.

    Amplitude grows with span and sag; whether it closes on the next phase
    depends on conductor spacing. Observed single-loop galloping reaches
    several metres on long transmission spans.

    ``amplitude_coefficient`` is anchored so that full onset produces a
    peak-to-peak amplitude of roughly 0.5-0.7x the static sag, the observed
    single-loop range. That anchor matters for more than realism: at a
    smaller coefficient the amplitude never approaches a 4 m phase spacing,
    :func:`kernels.phase_contact_risk` is pinned near zero everywhere and
    ``HazardIndexConfig.c1_contact`` becomes dead weight. At this value
    contact separates on geometry - ~0.04 on a short taut span against ~0.99
    on a long slack one - which is the behaviour the model claims.
    """

    amplitude_coefficient: float = Field(default=0.1, gt=0)
    max_amplitude_m: float = Field(default=8.0, gt=0)
    contact_scale_m: float = Field(default=0.8, gt=0)
    default_span_m: float = Field(default=250.0, gt=0)
    default_sag_fraction: float = Field(default=0.025, gt=0)
    default_phase_spacing_m: float = Field(default=4.0, gt=0)
    episode_threshold: float = Field(default=0.2, ge=0, le=1.0)
    episode_window_days: int = Field(default=30, ge=2)


class FavorabilityConfig(BaseModel):
    """Daily favorability weights.

    Kept additive while :func:`kernels.galloping_onset` stays
    multiplicative, so the output carries both a near-miss diagnostic and a
    probability that correctly reads zero when a leg is missing.
    """

    w_instability: float = Field(default=0.4, ge=0)
    w_wind: float = Field(default=0.3, ge=0)
    w_ice: float = Field(default=0.3, ge=0)


class ChronicConfig(BaseModel):
    """Chronic accumulation functional."""

    kappa: float = Field(default=1.5, gt=0)


class HazardIndexConfig(BaseModel):
    """Composite hazard-index weights and logistic shape.

    Contact risk carries the most weight - it is the outage mechanism -
    with onset kept separate because a span can gallop hard without closing
    on another phase, and that still shock-loads hardware and structures.
    """

    c1_contact: float = Field(default=0.48, ge=0)
    c2_onset: float = Field(default=0.22, ge=0)
    c3_amplitude: float = Field(default=0.18, ge=0)
    c4_episode: float = Field(default=0.12, ge=0)
    #: ZEROED on 2026-10-22, structurally. The chronic functional is
    #: ``rolling_cumulative_exposure`` - an UNBOUNDED running cumsum - so
    #: it is monotone in the length of the record and has no fixed
    #: reference to normalise against: its scale is set by how many days
    #: were asked for, not by any physical quantity. Min-max hid that by
    #: rescaling it per run; with fixed references there is nothing
    #: defensible to divide it by. Wind's ``fatigue_damage`` was dropped
    #: for exactly this, after it was measured to be "time since record
    #: start" and scored 0.5663 alone.
    #:
    #: Its weight moves to c1_contact, keeping the sum at 1.0.
    c5_chronic: float = Field(default=0.0, ge=0)
    #: ZEROED on 2026-10-22, measured. ``examples/validate_physics_conformance.py``
    #: tested every numeric gold column of this hazard against the ordering
    #: claims its published physics requires, and ``galloping_anomaly`` INVERTED
    #: EVERY ONE of them - as it also did for the other two hazards tested
    #: the same way. The reason is structural rather than particular to
    #: any of them: an anomaly is a value minus its OWN climatology, so a
    #: cell that is permanently severe has an anomaly of zero while a mild
    #: cell having a slightly-less-mild day has a positive one. Blending
    #: that into an index meant to read as absolute severity works
    #: directly against it.
    #:
    #: Its weight moves to c1_contact rather than vanishing, so the weights
    #: still sum to 1.0 and the sigmoid centre keeps its meaning.
    #:
    #: The same change was already made for ice and snow by the
    #: fixed-reference work, and wind dropped the term entirely. Eight
    #: hazards still carried it when this was written; three have now been
    #: measured and corrected.
    c6_anomaly: float = Field(default=0.0, ge=0)
    # ``sigmoid_scale`` and ``sigmoid_center`` are GONE, not defaulted:
    # eec7f5b removed the logistic squash from this index but left both
    # parameters here and in the kernel signature, read by nothing.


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

    This hazard has no sequential-in-time recursion: galloping onset is a
    same-day coincidence of ice, wind and geometry, so the whole pipeline is
    a single vectorized pass with no day loop.
    """

    max_cells_per_panel: int = Field(default=1024, ge=1)


class GallopingHazardModelConfig(BaseModel):
    """Top-level Galloping Support model configuration."""

    model_version: str = "1.0.0"
    config_version: str = "1.0"
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    ice_shape: IceShapeConfig = Field(default_factory=IceShapeConfig)
    wind: WindConfig = Field(default_factory=WindConfig)
    amplitude: AmplitudeConfig = Field(default_factory=AmplitudeConfig)
    favorability: FavorabilityConfig = Field(default_factory=FavorabilityConfig)
    chronic: ChronicConfig = Field(default_factory=ChronicConfig)
    hazard_index: HazardIndexConfig = Field(default_factory=HazardIndexConfig)
    climatology: ClimatologyConfig = Field(default_factory=ClimatologyConfig)
    clipping: ClippingConfig = Field(default_factory=ClippingConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
