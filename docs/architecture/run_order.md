# Pipeline Run Order (Post-Refactor)

Single ordered DAG for a production or dev run. Historical and forecast modes
reuse the same topology; mode is selected per run via config.

```
1. Source ingestion / harmonization
   └── etl/bronze → etl/silver

2. Canonical grid / hex + region overlays
   └── spatial/ + domain config

3. Foundation engines (in build order)
   ├── 3a. Terrain Exposure & Shelter
   ├── 3b. Climatology / Anomaly / Event  (parallel with 3a)
   ├── 3c. Forecast Translation           (parallel with 3a, 3b)
   ├── 3d. Land-Surface Energy Balance    (after 3a, 3c)
   ├── 3e. Atmospheric Moisture           (after 3c, 3d)
   ├── 3f. Precipitation Phase            (after 3c, 3d, 3e)
   ├── 3g. Hydrologic State               (after 3a, 3c, 3d, 3f)
   └── 3h. Soil Physical State            (after 3d, 3g)

4. Refactored hazard models (parallel where no upstream hazard dep)
   ├── 4a. Wind Loading           (Terrain, Climatology, Forecast)
   ├── 4b. Thermal Stress         (Energy, Climatology, Forecast)
   ├── 4c. Atmospheric Corrosion  (Moisture, Terrain, Climatology, Forecast)
   ├── 4d. Ice Accretion          (Phase, Moisture, Energy, Forecast, Climatology)
   ├── 4e. Wet Snow Accretion     (Phase, Moisture, Energy, Terrain, Forecast)
   ├── 4f. Drought                (Hydrology, Energy, Soil, Climatology, Forecast)
   └── 4g. Soil Saturation        (Hydrology, Soil, Climatology, Forecast)

5. Downstream hazard models (consume upstream hazards + foundations)
   ├── 5a. Snow Shedding Support  (after 4d, 4e)
   └── 5b. Line Slap Support      (after 5a, 4d, 4e, 4a)

6. Future hazards (post-refactor)
   ├── Flood Support              (Hydrology, Terrain, Phase, Forecast)
   ├── Frost Heave                (Hydrology, Energy, Soil, Phase, Terrain)
   ├── Wet-Dry Cycling            (Moisture, Hydrology, Soil, Energy)
   ├── Salt Spray                 (Terrain, Moisture; needs Wind gold)
   ├── Wind-Induced Fatigue       (Terrain, Energy; needs Wind gold)
   ├── Thermal Sag                (Energy, Terrain; needs Wind gold)
   └── Galloping Support          (needs Wind gold AND Ice gold)

7. Future asset-level physical models
   └── consume hazards + foundation outputs
```

## Databricks Job topology

Each numbered step maps to one or more Databricks jobs. Suggested bundling:

| Job                                 | Tasks                                                |
|-------------------------------------|------------------------------------------------------|
| `bronze_silver_harmonize`           | Steps 1–2                                            |
| `foundation_static`                 | Steps 3a (terrain — infrequent rebuild)              |
| `foundation_climatology_rebuild`    | Step 3b (monthly rebuild cadence)                    |
| `foundation_daily_core`             | Steps 3c → 3h (daily, DAG within job)                |
| `hazards_primary`                   | Steps 4a–4g (daily, parallel tasks)                  |
| `hazards_downstream`                | Steps 5a, 5b                                         |

Task-level dependencies within jobs mirror the DAG above. Foundation daily
core runs as a single job with internal task graph so Spark session reuse is
natural.

## Historical vs forecast mode

Set `mode` on the Forecast Translation job; it propagates to downstream
engines via config. Every table carries `mode` as a column, so consumers can
filter by mode without separate table families.

- `historical_mode`: step 3c emits from historical analyses; no forecast
  horizon rows.
- `short_term_forecast_mode`: step 3c emits deterministic / high-res
  forecast; steps 3d–3h consume forecast forcing; step 4 emits hazard
  horizons.
- `medium_term_forecast_mode`: same as short-term with ensemble members.
- `long_term_planning_mode`: climatology/scenario forcing; only engines
  with long-range physics engage (drought, corrosion cumulative exposure).

## Parallelism

Step 3 has three independent roots (3a, 3b, 3c) — run in parallel. Within
step 4, hazards are pairwise independent — fan-out at the job level. Step 5
sequences after step 4 for its upstream hazards only; unrelated hazards run
concurrently.
