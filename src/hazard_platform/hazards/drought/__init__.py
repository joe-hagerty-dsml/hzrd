"""Dryness and Drought hazard model.

Foundation-consuming hazard that combines a CWD (Climatic Water Deficit)
core signal with an SPEI-style standardized long-window anomaly overlay,
soil-dryness persistence, and a static shrink-swell exposure modifier.

Foundation delegations
----------------------

- ``energy_balance.reference_et_hargreaves``    — daily ET0 from T_min/T_max + Ra
- ``hydrology.climatic_water_deficit``          — daily CWD = ET0 - P_eff
- ``hydrology.antecedent_precipitation``        — rolling-sum precip
- ``hydrology.wetness_persistence``             — rolling-mean saturation
- ``soil_state.shrink_swell_susceptibility``    — static clay-driven exposure
- ``temporal.rolling.rolling_sum``              — cumulative CWD windows
- ``temporal.rolling.rolling_mean``             — SPEI window aggregation
- ``temporal.rolling.rolling_cumulative_exposure`` — chronic drought functional

Drought-specific physics — the SPEI z-score against a per-cell monthly
climatology, the desiccation favorability composite, the shrink-swell
exposure modulation, the composite hazard index — stays in
:mod:`hazard_platform.hazards.drought.kernels`. The per-cell climatology
block stays local because the foundation Climatology engine is currently
silver-observation-only.
"""

from hazard_platform.hazards.drought.pipeline import DroughtHazardPipeline

__all__ = ["DroughtHazardPipeline"]
