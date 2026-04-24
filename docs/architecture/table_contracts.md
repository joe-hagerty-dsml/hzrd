# Foundation Table Contracts

All foundation outputs are Delta tables in Unity Catalog under
`<catalog>.foundation.*` (dev/staging/prod defined in `configs/catalog/`).

Every table carries the canonical spatial + temporal + metadata field set
below, plus table-specific value columns.

## Canonical required fields

### Spatial
| Field           | Type      | Notes                                      |
|-----------------|-----------|--------------------------------------------|
| `grid_cell_id`  | string    | Stable internal grid key                   |
| `hex_id`        | string    | H3 res 9 index (`h3_index_res9`)           |
| `geometry`      | binary    | WKB geometry (EPSG:4326)                   |
| `centroid_lat`  | double    | Cell centroid latitude                     |
| `centroid_lon`  | double    | Cell centroid longitude                    |
| `canonical_crs` | string    | Always `"EPSG:4326"`                       |

### Temporal
| Field                    | Type      | Nullable | Notes                                    |
|--------------------------|-----------|----------|------------------------------------------|
| `date`                   | date      | no       | Observation / forecast valid date        |
| `forecast_issue_time`    | timestamp | yes      | Null in historical mode                  |
| `forecast_valid_time`    | timestamp | yes      | Null in historical mode                  |
| `forecast_horizon_hours` | int       | yes      | Null in historical mode                  |
| `mode`                   | string    | no       | `historical` | `short_term` | `medium_term` | `long_term` |
| `scenario_type`          | string    | yes      | Only for long-term / scenario runs       |
| `ensemble_member`        | int       | yes      | Null if deterministic                    |

### Metadata
| Field                   | Type      | Notes                             |
|-------------------------|-----------|-----------------------------------|
| `source_forcing`        | string    | e.g. `"obs"`, `"hrrr"`, `"gefs"`  |
| `quality_flag`          | string    | `"ok"` / `"warn"` / `"fail"` + reason |
| `model_version`         | string    | Semver of engine that wrote row   |
| `config_version`        | string    | Hash or semver of config applied  |
| `run_id`                | string    | UUID per engine invocation        |
| `processing_timestamp`  | timestamp | Write-time                        |

## Per-engine value columns

Below lists value columns (beyond canonical fields). Unit and bounds noted
where they matter. All numeric columns are `double` unless stated.

### Terrain Exposure & Shelter
| Table                                          | Columns                                              |
|------------------------------------------------|------------------------------------------------------|
| `foundation.terrain_elevation`                 | `elevation_m`                                        |
| `foundation.terrain_slope`                     | `slope_deg` ∈ [0, 90]                                |
| `foundation.terrain_aspect`                    | `aspect_deg` ∈ [0, 360)                              |
| `foundation.terrain_flow_accumulation`         | `flow_accumulation`                                  |
| `foundation.terrain_topographic_wetness_index` | `twi`                                                |
| `foundation.terrain_relief_position`           | `relief_position` ∈ [-1, 1]                          |
| `foundation.terrain_wind_exposure`             | `wind_exposure` ∈ [0, 1]                             |
| `foundation.terrain_wind_shelter`              | `wind_shelter` ∈ [0, 1]                              |
| `foundation.terrain_solar_exposure`            | `solar_exposure` ∈ [0, 1]                            |
| `foundation.terrain_roughness_length`          | `z0_m`                                               |
| `foundation.terrain_land_water_class`          | `land_water_class` (string)                          |
| `foundation.terrain_coastal_exposure`          | `coastal_exposure` ∈ [0, 1], `distance_to_coast_km`  |
| `foundation.terrain_open_water_adjacency`      | `open_water_fraction` ∈ [0, 1]                       |

### Climatology / Anomaly / Event
| Table                              | Columns                                                  |
|------------------------------------|----------------------------------------------------------|
| `foundation.climatology_monthly`   | `variable`, `month`, `mean`, `std`                       |
| `foundation.climatology_seasonal`  | `variable`, `season`, `mean`, `std`                      |
| `foundation.percentile_surfaces`   | `variable`, `value`, `percentile` ∈ [0, 1]               |
| `foundation.anomaly_surfaces`      | `variable`, `anomaly`, `z_anomaly`                       |
| `foundation.threshold_surfaces`    | `variable`, `threshold`, `exceedance_flag`               |
| `foundation.event_segments`        | `variable`, `event_id`, `start`, `end`, `duration_days`, `max_intensity`, `cumulative_intensity`, `antecedent_state`, `recovery_period_days` |
| `foundation.return_period_proxy`   | `variable`, `return_period_years`                        |
| `foundation.extreme_event_counts`  | `variable`, `window_days`, `count`                       |

### Forecast Translation
| Table                                        | Columns                                                 |
|----------------------------------------------|---------------------------------------------------------|
| `foundation.forecast_forcing_short_term`     | `variable`, `value`                                     |
| `foundation.forecast_forcing_medium_term`    | `variable`, `value`                                     |
| `foundation.forecast_forcing_long_term`      | `variable`, `value`                                     |
| `foundation.forecast_horizon_index`          | `horizon_bucket`, `horizon_start`, `horizon_end`        |
| `foundation.forecast_state_initialization`   | `variable`, `initial_value`, `init_source`              |
| `foundation.forecast_ensemble_metadata`      | `ensemble_system`, `member_count`, `init_cycle`         |
| `foundation.forecast_quality_summary`        | `qc_group`, `pass_fraction`, `fail_reasons`             |

### Energy Balance
| Table                                                 | Columns                         |
|-------------------------------------------------------|---------------------------------|
| `foundation.energy_surface_temperature_proxy`         | `t_surface_c`                   |
| `foundation.energy_net_radiation_proxy`               | `r_net_w_m2`                    |
| `foundation.energy_solar_warming_support`             | `solar_warming` ∈ [0, 1]        |
| `foundation.energy_melt_thaw_support`                 | `melt_thaw` ∈ [0, 1]            |
| `foundation.energy_drying_energy_support`             | `drying_energy` ∈ [0, 1]        |
| `foundation.energy_evaporative_demand`                | `evap_demand_mm_day`            |
| `foundation.energy_reference_et_proxy`                | `et0_mm_day`                    |
| `foundation.energy_freeze_thaw_transition_energy`     | `ft_energy`                     |

### Moisture / Wetness
| Table                                           | Columns                          |
|-------------------------------------------------|----------------------------------|
| `foundation.moisture_time_of_wetness`           | `tow_k_days`, `window_days`      |
| `foundation.moisture_wetness_indicator`         | `w_flag` ∈ {0,1}                 |
| `foundation.moisture_wet_dry_cycles`            | `wd_cycle_count`, `window_days`  |
| `foundation.moisture_humidity_persistence`      | `rh_persistence` ∈ [0, 1]        |
| `foundation.moisture_condensation_favorability` | `cond_fav` ∈ [0, 1]              |
| `foundation.moisture_surface_retention`         | `surface_retention` ∈ [0, 1]     |
| `foundation.moisture_drying_rate_proxy`         | `drying_rate_proxy`              |

### Phase Partitioning
| Table                                             | Columns                        |
|---------------------------------------------------|--------------------------------|
| `foundation.phase_liquid_fraction`                | `f_liq` ∈ [0, 1]               |
| `foundation.phase_snow_fraction`                  | `f_snow` ∈ [0, 1]              |
| `foundation.phase_freezing_rain_support`          | `fr_support` ∈ [0, 1]          |
| `foundation.phase_wet_snow_support`               | `ws_support` ∈ [0, 1]          |
| `foundation.phase_mixed_precip_support`           | `mixed_support` ∈ [0, 1]       |
| `foundation.phase_rain_on_snow_support`           | `ros_support` ∈ [0, 1]         |
| `foundation.phase_near_freezing_precipitation`    | `p_nf_mm`                      |

### Hydrologic State
| Table                                             | Columns                        |
|---------------------------------------------------|--------------------------------|
| `foundation.hydro_effective_precipitation`        | `p_eff_mm`                     |
| `foundation.hydro_infiltration_capacity`          | `i_cap_mm_day`                 |
| `foundation.hydro_actual_infiltration`            | `i_mm_day`                     |
| `foundation.hydro_surface_runoff`                 | `r_mm_day`                     |
| `foundation.hydro_drainage`                       | `drain_mm_day`                 |
| `foundation.hydro_soil_storage`                   | `s_mm`                         |
| `foundation.hydro_soil_saturation`                | `sat` ∈ [0, 1+]                |
| `foundation.hydro_flow_concentration`             | `flow_concentration`           |
| `foundation.hydro_ponding`                        | `pond_mm`                      |
| `foundation.hydro_shallow_groundwater_proxy`      | `gw_proxy`                     |
| `foundation.hydro_wetness_persistence`            | `w_persist` ∈ [0, 1]           |
| `foundation.hydro_antecedent_precipitation`       | `api_mm`, `window_days`        |
| `foundation.hydro_climatic_water_deficit`         | `cwd_mm`                       |

### Soil Physical State
| Table                                                | Columns                         |
|------------------------------------------------------|---------------------------------|
| `foundation.soil_storage_capacity`                   | `awc_mm`                        |
| `foundation.soil_drainage_limitation`                | `dl` ∈ [0, 1]                   |
| `foundation.soil_restrictive_layer_support`          | `restrictive_depth_m`, `rl_support` ∈ [0, 1] |
| `foundation.soil_shrink_swell_support`               | `ss_support` ∈ [0, 1]           |
| `foundation.soil_frost_susceptibility`               | `fs_support` ∈ [0, 1]           |
| `foundation.soil_frozen_state_support`               | `fz_support` ∈ [0, 1]           |
| `foundation.soil_moisture_cycle_amplitude`           | `mca`                           |
| `foundation.soil_foundation_instability_support`     | `fi_support` ∈ [0, 1]           |
| `foundation.soil_underground_moisture_exposure`      | `ume` ∈ [0, 1]                  |

## Registry convention

- All foundation outputs register via `hazard_platform.schemas._registry` under
  keys `foundation.<table_name>`.
- `hazard_platform.foundation.<engine>.schemas` is the authoritative
  StructType module per engine.
- Base canonical fields live in `hazard_platform.foundation._base.schemas`
  as `FOUNDATION_SPATIAL`, `FOUNDATION_TEMPORAL`, `FOUNDATION_METADATA` and
  are concatenated into per-table StructTypes to prevent drift.
