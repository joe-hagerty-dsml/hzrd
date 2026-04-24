# Target Repository Structure

Post-refactor layout. Existing hazard code under `hazards/` and `features/` is
preserved; new `foundation/` package is introduced and hazards migrate to
import from it.

```
src/hazard_platform/
├── foundation/                        # NEW — shared environmental-state engines
│   ├── __init__.py
│   ├── _base/
│   │   ├── __init__.py
│   │   ├── engine.py                  # FoundationEngine ABC
│   │   ├── pipeline.py                # FoundationEnginePipeline ABC (Spark wrapper)
│   │   └── schemas.py                 # FOUNDATION_SPATIAL/TEMPORAL/METADATA field sets
│   ├── terrain/
│   │   ├── __init__.py
│   │   ├── config.py                  # Pydantic config
│   │   ├── kernels.py                 # Pure numpy: slope, aspect, TWI, z0, exposure
│   │   ├── pipeline.py                # TerrainFoundationPipeline (Spark)
│   │   ├── schemas.py                 # foundation.terrain_* StructTypes
│   │   └── contracts.py               # Registry entries
│   ├── climatology/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── kernels.py                 # mean, std, percentile, anomaly, events
│   │   ├── pipeline.py
│   │   ├── schemas.py
│   │   └── contracts.py
│   ├── forecast/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── kernels.py                 # Ensemble aggregation, horizon alignment
│   │   ├── pipeline.py
│   │   ├── schemas.py
│   │   └── contracts.py
│   ├── energy_balance/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── kernels.py                 # T_surface, R_net, ET0, melt/thaw, drying
│   │   ├── pipeline.py
│   │   ├── schemas.py
│   │   └── contracts.py
│   ├── moisture/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── kernels.py                 # TOW, WDC, retention, drying rate
│   │   ├── pipeline.py
│   │   ├── schemas.py
│   │   └── contracts.py
│   ├── phase/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── kernels.py                 # f_liq, f_snow, FR, WS, ROS
│   │   ├── pipeline.py
│   │   ├── schemas.py
│   │   └── contracts.py
│   ├── hydrology/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── kernels.py                 # Water balance, runoff, infiltration, CWD
│   │   ├── pipeline.py
│   │   ├── schemas.py
│   │   └── contracts.py
│   └── soil_state/
│       ├── __init__.py
│       ├── config.py
│       ├── kernels.py                 # DL, FS, SS, FZ, FI, UME
│       ├── pipeline.py
│       ├── schemas.py
│       └── contracts.py
│
├── hazards/                           # existing — will import from foundation/
│   ├── wind/
│   ├── thermal/
│   ├── corrosion/
│   ├── ice/
│   ├── snow/
│   └── soil/
│
├── features/                          # existing — will import from foundation/
│   ├── ice_support/
│   ├── snow_shedding/
│   ├── snow_shedding_support/
│   ├── dynamic_release_support/
│   ├── line_slap_support/
│   ├── cumulative_degradation/
│   └── ...
│
├── etl/
│   ├── bronze/
│   ├── silver/
│   └── gold/
├── schemas/
│   ├── bronze.py
│   ├── silver.py
│   ├── gold.py
│   └── _registry.py
├── config/
│   ├── loader.py
│   └── models.py
├── spatial/
├── temporal/
├── catalog/
├── mock/
├── quality/
├── viz/
└── cli.py

configs/
├── foundation/                        # NEW
│   ├── terrain.yaml
│   ├── climatology.yaml
│   ├── forecast.yaml
│   ├── energy_balance.yaml
│   ├── moisture.yaml
│   ├── phase.yaml
│   ├── hydrology.yaml
│   └── soil_state.yaml
├── hazards/                           # existing — thresholds that duplicate foundation configs get removed
├── pipelines/
│   ├── bronze.yaml
│   ├── silver.yaml
│   ├── foundation.yaml                # NEW — foundation run config
│   └── gold.yaml
├── catalog/
└── domain/

jobs/
├── run_foundation_terrain.py              # NEW
├── run_foundation_climatology.py          # NEW
├── run_foundation_forecast_translation.py # NEW
├── run_foundation_energy_balance.py       # NEW
├── run_foundation_moisture.py             # NEW
├── run_foundation_phase.py                # NEW
├── run_foundation_hydrology.py            # NEW
├── run_foundation_soil_state.py           # NEW
├── run_refactor_existing_hazards.py       # NEW — orchestrator for post-refactor hazard runs
├── run_line_slap_support.py               # existing
├── run_snow_shedding_support.py           # existing
└── ...

tests/
├── unit/
│   ├── foundation/                        # NEW
│   │   ├── test_terrain_kernels.py
│   │   ├── test_climatology_kernels.py
│   │   ├── test_forecast_kernels.py
│   │   ├── test_energy_balance_kernels.py
│   │   ├── test_moisture_kernels.py
│   │   ├── test_phase_kernels.py
│   │   ├── test_hydrology_kernels.py
│   │   └── test_soil_state_kernels.py
│   └── ...  (existing hazard tests)
├── integration/
│   ├── test_foundation_pipelines.py       # NEW — each engine end-to-end on RI mock
│   ├── test_foundation_to_hazard_wiring.py # NEW — dependency contract tests
│   └── test_hazard_pipelines.py           # existing — updated to assert foundation calls
└── conftest.py

docs/
└── architecture/
    ├── foundational_engines.md
    ├── dependency_graph.md
    ├── refactor_plan.md
    ├── table_contracts.md
    ├── repo_structure.md
    ├── migration_plan.md
    └── run_order.md
```

## Import conventions

- Hazards import foundation APIs via `from hazard_platform.foundation.<engine>
  import <kernel_or_pipeline>`.
- `foundation/` never imports from `hazards/` or `features/` (one-way
  dependency — enforced in tests).
- Base ABCs in `foundation/_base/` define `run(inputs) -> OutputBundle` for the
  pure core and `publish(spark, cfg) -> None` for the Spark wrapper.
