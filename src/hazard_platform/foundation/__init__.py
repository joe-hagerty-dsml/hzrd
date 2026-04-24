"""Foundational environmental-state engines.

Shared backbone consumed by all hazard models. See
``docs/architecture/foundational_engines.md`` for the canonical spec and
``docs/architecture/dependency_graph.md`` for inter-engine and
engine-to-hazard dependencies.

Submodules:
    terrain:        Terrain Exposure and Shelter
    climatology:    Climatology / Anomaly / Event
    forecast:       Forecast Translation
    energy_balance: Land-Surface Energy Balance
    moisture:       Atmospheric Moisture / Wetness Regime
    phase:          Precipitation Phase Partitioning
    hydrology:      Hydrologic State
    soil_state:     Soil Physical State
"""
