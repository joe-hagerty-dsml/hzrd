"""Flood Support hazard model.

Foundation-consuming Phase-E hazard that scores daily surface-water and
inundation exposure for utility infrastructure: pad-mounted equipment,
substation yards, underground vaults, and pole foundations.

The model is built around total water input rather than rainfall alone.
Precipitation is phase-partitioned, snow accumulates in a pack, and the
foundation melt energetics release it, so spring melt and rain-on-snow
events are represented instead of being invisible to a rain-only signal.
That water input drives both the Hortonian (coefficient-driven) and
saturation-excess (capacity-driven) runoff mechanisms; the resulting
runoff is routed by terrain into flow concentration and ponding, and
combined with antecedent wetness, a multi-duration storm-burst screen,
and a static terrain susceptibility.

Foundation delegations
----------------------

- ``phase.wet_bulb_proxy_stull``                 - wet-bulb from T + RH
- ``phase.liquid_fraction`` / ``snow_fraction``  - rain / snow split
- ``phase.liquid_equivalent_precipitation``      - P_liq
- ``phase.snow_water_equivalent_proxy``          - new-snow SWE
- ``phase.rain_on_snow_support``                 - ROS coincidence
- ``energy_balance.melt_support``                - melt energetics
- ``hydrology.storage_capacity``                 - AWC storage
- ``hydrology.infiltration_capacity_from_hsg``   - HSG infiltration cap
- ``hydrology.runoff_coefficient``               - HSG + slope + saturation
- ``hydrology.surface_runoff``                   - Hortonian runoff
- ``hydrology.effective_precipitation``          - P_eff
- ``hydrology.actual_infiltration``              - capacity-limited I
- ``hydrology.antecedent_precipitation``         - 3 / 7 / 30 d totals
- ``hydrology.wetness_persistence``              - saturation persistence
- ``hydrology.flow_concentration``               - runoff x flow accumulation
- ``hydrology.ponding_proxy``                    - standing-water proxy
- ``hydrology.shallow_groundwater_proxy``        - water-table recursion
- ``terrain.topographic_wetness_index``          - TWI
- ``terrain.relief_position``                    - signed elevation anomaly
- ``temporal.rolling.rolling_sum`` / ``rolling_max``
                                                 - burst accumulations
- ``temporal.rolling.rolling_cumulative_exposure`` - chronic functional
- ``climatology.*``                              - monthly clim / anomaly / percentile

Flood-specific physics stays in
:mod:`hazard_platform.hazards.flood.kernels`: the snowpack bucket that
converts foundation melt *support* into melt *depth*, the total-water-input
combination, the infiltration-excess complement, the multi-duration burst
index, the static inundation susceptibility, the rain-on-snow
infiltration-blocking amplification, the favorability composite, and the
final hazard index.
"""

from hazard_platform.hazards.flood.pipeline import FloodHazardPipeline

__all__ = ["FloodHazardPipeline"]
