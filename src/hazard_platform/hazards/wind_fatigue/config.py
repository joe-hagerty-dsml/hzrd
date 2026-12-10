"""Configuration for the Wind-Induced Fatigue Support hazard model.

Thresholds that belong to shared physics live in ``configs/foundation/``
and reach this model through the foundation kernels; only wind-fatigue
parameters are declared here.

**Calibration status.** The flow-side numbers are literature-anchored: the
Strouhal number (~0.185), the aeolian wind band (roughly 1-7 m/s) and the
log-law turbulence estimate are all standard. The *damage*-side numbers
are not: ``BendingStrainConfig.scale`` lumps the Poffenberger-Swart
material and geometric terms into one constant, so ``bending_strain_ue``
and ``cumulative_fatigue_damage`` are RELATIVE magnitudes rather than
measured microstrain or a real remaining-life estimate. Do not read
``remaining_life_fraction`` as a maintenance forecast until that scale and
the S-N anchor are calibrated against measured conductor strain.

**The strain scale is now DERIVED, and it was a factor of 2.70 too low.**
``BendingStrainConfig.scale`` was a hand-set 500.0 lumping the
Poffenberger-Swart material and geometric terms. It is now computed from
five conductor properties, each with an independent datasheet or standards
value - see :func:`kernels.poffenberger_swart_scale`. The derived value for
the reference conductor is 1348.

What that was costing, measured in this hazard's own conformance regime - a
steady 3 m/s aeolian band with a damping index of 0.05::

    bending_strain_ue       before    after    endurance limit
      max                     49.6    133.8              150.0
      mean                    43.8    118.0

So the strain is now in the range aeolian fatigue actually occupies rather
than a quarter of it, and the old comment's own stated target - "a badly
damped span in the worst part of the band lands around 200-250
microstrain" - is approached instead of missed by 4x.

**It does NOT make damage engage at 3 m/s, and that is left alone.** No
cell-day in the band regime exceeds the limit either way: at 3 m/s the
shedding frequency is 19.8 Hz, so even at the amplitude cap the strain
cannot reach 150. Damage does engage elsewhere and always did -
``test_damage_peaks_inside_the_band_not_above_it`` asserts it is nonzero
at 5 and 7 m/s, and a 2 m/s low-damping fixture now reaches 169.7. An
earlier version of this note said the mechanism "never engages at the
shipped constants", which was measured in ONE regime and overstated:
it never engages at 3 m/s.

Pushing 3 m/s over the limit would need a lower endurance limit or a
higher amplitude cap, and neither follows from the physics. A conductor
that fatigues at 5-7 m/s and not at 3 is a result, not a shortfall.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ValidationConfig(BaseModel):
    """Physical plausibility bounds on the raw inputs."""

    temp_min_c: float = -60.0
    temp_max_c: float = 55.0
    wind_max_mps: float = 90.0


class FlowConfig(BaseModel):
    """Turbulence and the aeolian excitation window.

    ``low_mps`` / ``high_mps`` bracket the band where vortex shedding can
    sustain resonance. This is the model's central claim and the reason its
    exposure map is close to uncorrelated with the Wind Loading hazard's:
    the damaging regime is the benign-looking steady breeze, and a gale is
    both too turbulent and too heavily self-damped to matter.
    """

    measurement_height_m: float = Field(default=10.0, gt=0)
    ti_floor: float = Field(default=0.05, gt=0, lt=1.0)
    ti_ceiling: float = Field(default=0.45, gt=0, le=1.0)
    # Above this turbulence intensity coherent shedding breaks up, so ROUGH
    # terrain is protective - the opposite of the usual shelter intuition.
    reference_ti: float = Field(default=0.15, gt=0)
    ti_exponent: float = Field(default=3.0, gt=0)
    low_mps: float = Field(default=1.0, ge=0)
    high_mps: float = Field(default=7.0, gt=0)
    edge_sigma_mps: float = Field(default=1.5, gt=0)
    steadiness_reference_std_mps: float = Field(default=2.0, gt=0)
    steadiness_window_days: int = Field(default=3, ge=2)
    default_z0_m: float = Field(default=0.1, gt=0)


class ConductorConfig(BaseModel):
    """Conductor geometry and response.

    ``strouhal`` at 0.185 is the standard circular-cylinder value in the
    relevant Reynolds range. ``max_amplitude_ratio`` is the peak antinode
    amplitude as a fraction of diameter for an undamped span, which for
    bare conductor tops out near 0.3-1.0.
    """

    strouhal: float = Field(default=0.185, gt=0)
    default_diameter_m: float = Field(default=0.028, gt=0)
    default_damping_index: float = Field(default=0.3, ge=0, le=1.0)
    max_amplitude_ratio: float = Field(default=0.5, gt=0)
    # Cooling tightens the conductor: tension and natural frequencies rise,
    # self-damping falls. The classic aeolian condition is a cold calm
    # night, not a storm.
    tension_reference_temp_c: float = 15.0
    tension_per_degree: float = Field(default=0.01, ge=0)
    tension_max_factor: float = Field(default=1.4, gt=1.0)
    active_fraction: float = Field(default=0.5, ge=0, le=1.0)


class BendingStrainConfig(BaseModel):
    """Clamp bending strain, Poffenberger-Swart DERIVED.

    ``scale`` used to be a single hand-set 500.0 lumping "the flexural
    rigidity and wave-number terms of the real relation", described here as
    "the single most important number to calibrate". It is now computed
    from five conductor properties by
    :func:`kernels.poffenberger_swart_scale`, every one of which has an
    independent datasheet or standards value - which is the difference
    between a parameter that can be checked and one that cannot.

    IT ALSO DID NOT MEET ITS OWN STATED TARGET. The old comment said 500.0
    was "set so that a badly damped span in the worst part of the band
    lands around 200-250 microstrain peak-to-peak". Measured in this
    hazard's own conformance regime, with the pinned damping index of 0.05
    and a steady 3 m/s band, it reached 49.6 - a quarter of the low end.
    The consequence was that the damage mechanism never engaged at all: no
    cell-day exceeded the 150 endurance limit, so
    ``cumulative_fatigue_damage`` was identically zero while carrying the
    largest weight in the index.

    The derived value for the reference conductor is 1348, 2.70x the
    shipped constant, which brings the same regime to 134 microstrain. That
    is below the endurance limit and deliberately not nudged over it: 134
    against a 150 limit is the physics landing where it lands, and a
    conductor that fatigues only in conditions worse than a moderate band
    is the correct behaviour rather than a disappointing one.

    The defaults describe a reference ACSR Drake, 28.1 mm - the same
    conductor the diameter default already assumes. They are literature
    values and NOT fitted. Tension is the strongest lever, so a real
    everyday tension is the first thing to replace.
    """

    #: Aluminium strand diameter, m. Datasheet quantity.
    strand_diameter_m: float = Field(default=4.44e-3, gt=0)
    #: Composite flexural rigidity EI, N m^2. Datasheet ormeasured.
    flexural_rigidity_nm2: float = Field(default=1600.0, gt=0)
    #: Everyday tension, N. ~20 % of a ~140 kN rated strength here, which is
    #: a normal design choice rather than a property of the conductor.
    tension_n: float = Field(default=28000.0, gt=0)
    #: Mass per unit length, kg/m. Datasheet quantity.
    mass_per_length_kg_m: float = Field(default=1.628, gt=0)
    #: Standard Poffenberger-Swart measurement offset from the last point
    #: of contact, m. Fixed at 89 mm by IEEE 1368 / CIGRE practice - this
    #: is a convention, not a tunable.
    measurement_offset_m: float = Field(default=0.089, gt=0)

    @property
    def scale(self) -> float:
        """Microstrain per (m . Hz), from the five properties above."""
        from hazard_platform.hazards.wind_fatigue.kernels import (
            poffenberger_swart_scale,
        )

        return poffenberger_swart_scale(
            strand_diameter_m=self.strand_diameter_m,
            flexural_rigidity_nm2=self.flexural_rigidity_nm2,
            tension_n=self.tension_n,
            mass_per_length_kg_m=self.mass_per_length_kg_m,
            measurement_offset_m=self.measurement_offset_m,
        )


class DamageConfig(BaseModel):
    """S-N curve with an endurance limit.

    The endurance limit is what makes the model discriminate at all. At
    ~10^6 cycles a day, a power law with no cut-off drives every cell with
    any nonzero strain past ``D = 1`` within a season, and the output
    becomes a map of wherever the wind blows rather than a ranking.
    150 microstrain peak-to-peak is the customary safe-design figure for
    ACSR.
    """

    endurance_limit_microstrain: float = Field(default=150.0, ge=0)
    reference_strain_microstrain: float = Field(default=200.0, gt=0)
    # Anchored so a badly damped span sitting in the worst part of the
    # band fails in years, not months. With the exponent of 5 this is the
    # number that sets the absolute timescale, and it is uncalibrated -
    # see the YAML.
    cycles_to_failure_at_reference: float = Field(default=5.0e9, gt=0)
    slope_exponent: float = Field(default=5.0, gt=0)
    exceedance_window_days: int = Field(default=30, ge=2)


class FavorabilityConfig(BaseModel):
    """Daily aeolian-excitation favorability weights."""

    w_window: float = Field(default=0.45, ge=0)
    w_suppression: float = Field(default=0.35, ge=0)
    w_steadiness: float = Field(default=0.20, ge=0)


class ChronicConfig(BaseModel):
    """Chronic accumulation functional on the favorability signal."""

    kappa: float = Field(default=1.5, gt=0)


class HazardIndexConfig(BaseModel):
    """Composite hazard-index weights and logistic shape.

    Accumulated damage carries the most weight - it is the quantity that
    decides whether a span needs dampers - with strain kept separate
    because a span can be running above its endurance limit today without
    having accumulated much history yet.
    """

    #: UNCHANGED when the chronic and anomaly terms were zeroed. The
    #: index divides by the weight TOTAL, so removing a term already
    #: renormalises the rest proportionally and preserves the relative
    #: balance the model declared. An earlier version of this change
    #: bumped this weight to absorb the freed amount, which was
    #: gratuitous hand-weighting: it altered the relative balance for
    #: no reason and had no justification beyond keeping a sum at 1.0.
    #: MEASURED DORMANT IN THE AEOLIAN BAND. On the conformance ``band``
    #: regime (1-7 m/s) ``bending_strain_ue`` is 117.95 microstrain
    #: against the 150 microstrain endurance limit, so
    #: ``cumulative_fatigue_damage`` is identically zero and this
    #: weight - the largest of the six - contributes nothing. With
    #: ``c4_exceedance`` 0.12 resting on the same threshold, 42 % of the
    #: index weight is inactive in the band, and favorability plus
    #: strain carry the whole index there.
    #:
    #: That is what an endurance limit MEANS and the physics is right;
    #: the open question is the weighting, and it belongs to
    #: ``validation/fitting.py`` rather than to a hand adjustment here.
    #: Found by ``examples/measure_config_sensitivity.py``, which
    #: reported ``index_min`` equal to the baseline for ten of this
    #: hazard's fourteen constants - the signature of a one-sided index.
    c1_damage: float = Field(default=0.30, ge=0)
    c2_favorability: float = Field(default=0.18, ge=0)
    c3_strain: float = Field(default=0.22, ge=0)
    c4_exceedance: float = Field(default=0.12, ge=0)
    #: ZEROED, structurally. ``chronic_fatigue_functional`` is an
    #: UNBOUNDED running cumsum, so it is monotone in the length of the
    #: record and has no fixed reference to normalise against: its scale is
    #: set by how many days were asked for, not by any physical quantity.
    #: Min-max hid that by rescaling it per run. Wind's ``fatigue_damage``
    #: was dropped for exactly this after being measured as "time since
    #: record start", and frost heave, galloping and wet-dry lost the same
    #: term to eec7f5b.
    c5_chronic: float = Field(default=0.0, ge=0)
    #: ZEROED. An anomaly is a value minus its OWN climatology, so a cell
    #: that is permanently severe scores zero while a mild cell having a
    #: less-mild day scores positive - which works directly against an
    #: index meant to read as absolute severity. Measured, the
    #: ``*_anomaly`` term INVERTED every ordering claim in all three
    #: hazards tested for it.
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
    1024 default -- throughput peaks in the middle, because larger
    panels stop being cache-resident.

    This hazard has no sequential-in-time recursion at all: fatigue
    accumulation is a plain cumulative sum, so the whole pipeline is a
    single vectorized pass and the panel loop has no inner day loop.
    """

    max_cells_per_panel: int = Field(default=1024, ge=1)


class WindFatigueHazardModelConfig(BaseModel):
    """Top-level Wind-Induced Fatigue Support model configuration."""

    model_version: str = "1.0.0"
    config_version: str = "1.0"
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    flow: FlowConfig = Field(default_factory=FlowConfig)
    conductor: ConductorConfig = Field(default_factory=ConductorConfig)
    bending: BendingStrainConfig = Field(default_factory=BendingStrainConfig)
    damage: DamageConfig = Field(default_factory=DamageConfig)
    favorability: FavorabilityConfig = Field(default_factory=FavorabilityConfig)
    chronic: ChronicConfig = Field(default_factory=ChronicConfig)
    hazard_index: HazardIndexConfig = Field(default_factory=HazardIndexConfig)
    climatology: ClimatologyConfig = Field(default_factory=ClimatologyConfig)
    clipping: ClippingConfig = Field(default_factory=ClippingConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
