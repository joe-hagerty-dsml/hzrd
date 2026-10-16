"""Configuration for the Tropical Cyclone hazard model.

Every default here is either a published constant, a measured value, or a
declared assumption - the third category is named as such rather than left to
look like the first two.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class TrackConfig(BaseModel):
    """How the best-track catalog is read onto cells."""

    #: HURDAT2 reports at 00, 06, 12 and 18 UTC, plus off-grid fixes at
    #: landfall and at peak. Six hours is the SPACING of the regular fixes
    #: and the width each one is taken to represent; see
    #: ``kernels.duration_above_hours`` for the error that introduces.
    fix_interval_hours: float = Field(default=6.0, gt=0)

    #: Fixes further than this from every cell are skipped before the wind
    #: field is evaluated. 1,500 km clears the largest 34 kt radius in the
    #: archive - Sandy's 530 nm, or 982 km - with room for a cell sitting
    #: well inland of the nearest track point.
    max_influence_km: float = Field(default=1500.0, gt=0)

    #: Below this the wind is not recorded at all, so the cell reads as
    #: unaffected rather than carrying a rounding artefact.
    min_wind_mps: float = Field(default=0.5, ge=0)

    #: Only seasons from 2004 carry the quadrant radii the wind field is
    #: built from. Running earlier would silently fall back to no field at
    #: all, so the floor is explicit.
    first_usable_season: int = Field(default=2004, ge=1851)


class WindConfig(BaseModel):
    """Wind loading and damage."""

    air_density_kg_m3: float = Field(default=1.225, gt=0)

    #: Damage reference speed. 33 m/s is hurricane force (64 kt), the
    #: threshold at which a cyclone is named a hurricane and the point
    #: structural damage begins in the Saffir-Simpson descriptions.
    damage_reference_mps: float = Field(default=33.0, gt=0)

    #: **A declared assumption, not a fitted value.** Wind LOAD goes as V^2;
    #: observed wind DAMAGE rises much faster, and the insurance literature
    #: uses exponents between about 4 and 9 for building stock. 4.0 is the
    #: conservative end of that range. This platform has no loss data of its
    #: own to fit it on, so it is a shape assumption - and because the
    #: composite min-max normalises afterwards, it changes the SPACING
    #: between storms rather than their order.
    damage_exponent: float = Field(default=4.0, gt=0)

    #: Tropical-storm force in m/s (34 kt), the threshold the duration term
    #: counts hours above.
    duration_threshold_mps: float = Field(default=17.49, gt=0)


class SurgeConfig(BaseModel):
    """Coastal surge EXPOSURE - not a surge height.

    A real surge needs a hydrodynamic model over actual bathymetry (SLOSH,
    ADCIRC). The difference is not a constant: a shallow shelf and a
    funnelling bay can treble what an open steep coast would see from the
    same storm. These two scales say "could surge plausibly reach here",
    nothing more.
    """

    #: Elevation e-folding scale. Recorded US surges have exceeded 8 m
    #: (Katrina's 8.5 m at Pass Christian), so 6 m keeps a cell at 10 m
    #: still faintly exposed rather than cutting it off at a hard edge that
    #: the DEM's own error could put a cell on either side of.
    elevation_scale_m: float = Field(default=6.0, gt=0)

    #: Inland reach e-folding scale. Surge penetration is dominated by local
    #: topography and river channels rather than straight-line distance, so
    #: this is deliberately gentle.
    reach_km: float = Field(default=10.0, gt=0)

    #: Gate the surge term on the wind blowing ONSHORE. Off, because measured
    #: it costs the term 2.7x - Spearman against property damage falls from
    #: +0.3255 to +0.1203 - and it hard-zeros 36 % of scored county-days
    #: rather than damping them. See ``kernels.surge_exposure`` for why it is
    #: removed rather than inverted, even though inverting scores best.
    use_onshore_gate: bool = False


class HazardIndexConfig(BaseModel):
    """Composite weights and the quiet-day gate.

    **The weights are hand-chosen, and MEASURED they do not earn themselves.**
    ``examples/validate_tropical_cyclone.py`` scores every term against
    reported property damage on the 386 county-days of 2016-2018 that carry
    both a modelled storm and a dollar figure:

    ===============================  ========
    term                             Spearman
    ===============================  ========
    ``integrated_wind_energy``       **+0.2541**
    ``tropical_cyclone_hazard_index`` +0.2365
    ``peak_wind_mps``                 +0.2205
    ``tropical_storm_hours``          +0.1864
    ``surge_exposure``                +0.0159
    ===============================  ========

    The composite is BELOW its own strongest single term. A paired bootstrap
    of the difference gives +0.0172 with a 95 % interval of [-0.0030,
    +0.0399] and P(energy wins) = 0.954 - so the evidence leans against the
    composite without clearing the interval, and the honest verdict is that
    **386 county-days cannot resolve the two**. That is reported rather than
    rounded either way.

    Deliberately NOT refitted on those 386 points. The terrain work in this
    repo established that a weight set is shipped on stability across folds
    rather than on mean score, and a fit this small has no stability to
    check. Four composites in this platform already lose to one of their own
    inputs; this one is recorded as a fifth rather than tuned until it wins.

    **The surge row above was an artefact, and re-measuring it changed the
    ranking.** That +0.0159 came from a run with no DEM or coastline, so
    elevation and coast distance fell back to constants and the term was
    EXACTLY constant - it carried literally no information, and the number
    was a tie-handling artefact rather than a weak signal. Re-run with 3DEP
    elevation over 256 coastal counties and Natural Earth coast geometry:

    ===============================  ===========  ==========
    term                             constant     real
    ===============================  ===========  ==========
    ``surge_exposure``               +0.0159 (!)  **+0.3255**
    ``integrated_wind_energy``       +0.2541      +0.2541
    ``tropical_cyclone_hazard_index`` +0.2365     +0.2460
    ===============================  ===========  ==========

    So with real terrain the STRONGEST single term is static coastal
    exposure, not wind. A paired bootstrap puts surge above the composite by
    +0.0819 with a 95 % interval of [-0.0328, +0.2022] and P = 0.915 -
    leaning, unresolved, and the same verdict as before with a different
    term in the lead. The weights still stand unfitted for the same reason:
    386 county-days have no fold stability to check. What has changed is
    that ``w_surge = 0.15`` was set believing surge a minor modulator, and
    the next revision should start from it being the strongest term.

    On the obvious objection - that distance to coast is really measuring
    expensive coastal real estate - the confound was measured rather than
    waved away. Using each county's total Storm Events record count as an
    exposure and reporting proxy, controlling for it moves surge from
    +0.3255 to **+0.3272** and energy from +0.2541 to +0.2672. The proxy is
    weak, though: it correlates only +0.018 with log damage, so a real
    control on population or insured value could still change this and has
    not been done.

    ``wind_damage_potential`` is rank-identical to ``peak_wind_mps`` by
    construction, because ``(V/Vref)**n`` is monotone in V: the damage
    exponent is INVISIBLE to any rank statistic, and only changes the
    spacing between terms inside the weighted sum.

    Why PRECIPITATION is deliberately absent, which is the most consequential
    choice here. Tropical cyclones flood, and gridMET daily precipitation
    scores AUC **0.939** against Storm Events tropical-storm days - higher
    than the wind field's 0.908. Putting it in this composite would let it
    dominate, and the result would rank "did it rain hard" rather than "was
    this cell in a cyclone's wind field", which is what ``flood`` already
    models from the same precipitation. The compounding is real and is left
    to a reader comparing the two hazards, rather than double-counted inside
    one of them.
    """

    w_damage: float = Field(default=0.45, ge=0, le=1.0)
    w_duration: float = Field(default=0.20, ge=0, le=1.0)
    w_energy: float = Field(default=0.20, ge=0, le=1.0)
    w_surge: float = Field(default=0.15, ge=0, le=1.0)

    sigmoid_scale: float = Field(default=6.0, gt=0)
    sigmoid_center: float = Field(default=0.35)

    #: Favorability at or below this reports a hazard of exactly 0.
    #:
    #: A plain ``sigmoid(scale * (0 - center))`` is about 0.12 at these
    #: parameters, and on any real run over 99 % of cell-days have no storm
    #: within a thousand kilometres - so that floor would not be a small
    #: offset, it would BE the field, and the downstream min-max would
    #: stretch the constant back into apparent structure. The gate is hard
    #: for that reason.
    quiet_day_floor: float = Field(default=1e-9, ge=0)


class ClippingConfig(BaseModel):
    """Output clipping bounds."""

    index_min: float = 0.0
    index_max: float = 1.0


class ExecutionConfig(BaseModel):
    """Panel batching. Affects run time and peak memory, never results."""

    cells_per_panel: int = Field(default=4096, gt=0)


class TropicalCycloneHazardModelConfig(BaseModel):
    """Top-level configuration.

    **No recovery term, deliberately.** Every accumulating hazard in this
    platform carries one, and the new-hazard checklist asks for it - so the
    absence is an answer rather than an omission. This hazard has no
    accumulating state to recover from: each storm's wind field is evaluated
    on the days it occurs and the index returns to zero afterwards, because
    the platform has no repair model and no asset state to carry damage in.
    A decay term would therefore be inventing a recovery from damage that is
    not represented. Two hurricanes a fortnight apart really are worse than
    one, and this model does not say so; that belongs with an asset-state
    layer, not here.

    **No spin-up window.** The rolling-window hazards are blind for their
    first k-1 days and step when the window fills. Each cyclone here is
    self-contained within its own fixes, so a run can start on any date
    without a burn-in - which also means there is no step artefact to
    disclose.
    """

    track: TrackConfig = Field(default_factory=TrackConfig)
    wind: WindConfig = Field(default_factory=WindConfig)
    surge: SurgeConfig = Field(default_factory=SurgeConfig)
    hazard_index: HazardIndexConfig = Field(default_factory=HazardIndexConfig)
    clipping: ClippingConfig = Field(default_factory=ClippingConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)

    model_version: str = "tropical_cyclone-0.1.0"
    config_version: str = "tropical_cyclone-config-0.1.0"
