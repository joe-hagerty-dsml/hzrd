"""Frost Heave Support hazard model.

Foundation-consuming Phase-E hazard that scores seasonal frost heave and
spring thaw weakening for utility infrastructure: pole and tower
foundations, pad-mounted equipment, buried vaults and the access roads
that reach them.

The model is built around the frost-heave triad. Heave needs a
**frost-susceptible soil**, a **freezing front moving through it**, and
**water supplied to that front**, all at once; any one missing and there
is no heave, so the composite is multiplicative rather than a weighted
sum of conveniently cold days.

Two things make this more than a temperature threshold:

- **Rate dependence.** Following Konrad & Morgenstern's segregation
  potential, ice lenses grow fastest at a *moderate* rate of frost
  penetration. A fast-advancing front freezes pore water where it sits
  and heaves very little; a slow front draws water to itself by
  cryosuction and grows thick lenses. The coldest day of a winter is
  therefore rarely the most damaging one.
- **Snow insulation.** A persistent snowpack can keep the ground from
  freezing at all through a cold winter. Without it the model would
  predict its deepest frost exactly where snow is deepest, which is
  backwards.

The damage arrives twice: as heave lifting foundations, and then as
**thaw weakening**, when ice-rich soil thaws to a saturated, low-strength
state and lets those same foundations settle or lean. The second is
generally the more destructive, so it enters the hazard index with its
own weight rather than being folded into the heave term.

Foundation delegations
----------------------

- ``energy_balance.mean_temperature`` / ``diurnal_range``
- ``energy_balance.surface_temperature_proxy``   - soil-surface T, not 2 m air
- ``energy_balance.solar_warming_support`` / ``wind_cooling_support``
  / ``wetness_cooling_support``                  - surface-energy terms
- ``energy_balance.warming_rate`` / ``thaw_support``
- ``energy_balance.freeze_thaw_transition_support`` - cycling
- ``energy_balance.reference_et_hargreaves``     - ET0 for the water store
- ``phase.wet_bulb_proxy_stull`` / ``liquid_fraction`` - rain / snow split
- ``soil_state.frost_susceptibility``            - silt/clay lensing index
- ``soil_state.frozen_state_support``            - frozen gate
- ``soil_state.moisture_cycle_amplitude``        - wet/dry swing
- ``hydrology.storage_capacity`` / ``soil_saturation``
- ``hydrology.actual_infiltration`` / ``drainage_above_field_capacity``
  / ``actual_evapotranspiration`` / ``update_soil_storage``
- ``hydrology.shallow_groundwater_proxy``        - water-table recursion
- ``terrain.topographic_wetness_index``          - TWI
- ``temporal.rolling.*``                         - degree-day and cycle windows
- ``temporal.panels``                            - cell-panel execution
- ``climatology.*``                              - monthly clim / anomaly / percentile

``foundation.soil_drainage_limitation`` is consumed as *support* - an
upstream soil-state engine output - rather than recomputed here.

Frost-heave-specific physics stays in
:mod:`hazard_platform.hazards.frost_heave.kernels`: the freezing and
thawing degree-day accounting, the frost-depth front with thaw retreat,
the capillary water supply, the segregation potential, the heave rate and
its seasonal accumulation with relaxation, the thaw-weakening index, the
favorability composite and the final hazard index.
"""

from hazard_platform.hazards.frost_heave.pipeline import FrostHeaveHazardPipeline

__all__ = ["FrostHeaveHazardPipeline"]
