"""Wet-Dry Cycling hazard model.

Foundation-consuming Phase-E hazard that scores the cyclic fatigue of
repeated soil-moisture swings on buried and shallow-founded utility
assets: pole and tower foundations in expansive clay, buried vaults and
conduit, pad-mounted equipment, and the coatings and timber that cycle
wet and dry with them.

Not the same as the two hazards it sounds like
---------------------------------------------

- **Corrosion** counts transitions of a *binary surface* wetness flag,
  because atmospheric electrochemistry cares how often the electrolyte
  film forms and breaks.
- **Drought** scores *sustained, one-directional* drying - cumulative
  water deficit, and a soil's shrink-swell exposure while it is dry.
- **This model** scores the **swing itself**: how far the soil moves
  between wet and dry, how often, and what that repeated strain does to
  what is buried in it.

The distinguishing physics
--------------------------

**Damage scales with cycle amplitude, not cycle count.** A swing from
30% to 90% saturation does far more work on a clay than one from 70% to
80%, yet a binary-threshold counter scores them identically. So the
accounting is borrowed from fatigue: turning points are extracted from
the saturation series with a deadband, the *range* of each half-cycle is
converted to a swell strain, and damage accumulates as
``(strain / strain_ref) ** m``. With ``m > 1`` a handful of large
seasonal swings dominates thousands of small ones - which is how
expansive-soil foundation damage is observed to accumulate, and which a
cycle count structurally cannot express. On a synthetic test, two series
with an identical 78 half-cycles differ in accumulated damage by ~100x.

**Desiccation cracking is a ratchet with positive feedback.** Deep
drying opens cracks; cracks then admit the next storm far faster than the
soil matrix would, so the soil wets up further and the *next* swing is
larger still. Crack depth accumulates, amplifies subsequent cycles, and
closes only slowly as the soil swells shut. That feedback is why the
worst cells are the ones with a history, and it is what forces the water
balance, the detector and the crack depth to be resolved in a single
day loop rather than as separate passes.

Foundation delegations
----------------------

- ``hydrology.storage_capacity`` / ``soil_saturation``
  / ``actual_infiltration`` / ``drainage_above_field_capacity``
  / ``actual_evapotranspiration``                  - the water balance
- ``moisture.wetness_indicator`` / ``time_of_wetness``
  / ``wet_dry_cycle_count``                        - surface cycling
- ``moisture.drying_rate_proxy`` / ``surface_retention``
                                                   - cycle severity
- ``soil_state.shrink_swell_susceptibility``       - clay expansiveness
- ``soil_state.moisture_cycle_amplitude``          - windowed swing range
- ``energy_balance.mean_temperature``
  / ``reference_et_hargreaves``                    - drying demand
- ``temporal.rolling.*`` / ``temporal.panels``      - windows + execution
- ``climatology.*``                                - clim / anomaly / percentile

``foundation.moisture.wet_dry_cycle_count`` is kept deliberately: it
supplies the surface material signal, and it is the naive baseline the
amplitude-weighted soil accounting is measured against.

Wet-dry-specific physics stays in
:mod:`hazard_platform.hazards.wet_dry.kernels`: the deadband
turning-point extraction, the swell strain, the Miner-style damage
increment, the desiccation crack depth and its infiltration feedback, the
material-cycling term, the favorability composite and the final index.
"""

from hazard_platform.hazards.wet_dry.pipeline import WetDryHazardPipeline

__all__ = ["WetDryHazardPipeline"]
