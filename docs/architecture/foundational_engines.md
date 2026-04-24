# Foundational Environmental State Engines

This document is the canonical spec for the 8 foundational engines that underpin
all hazard models. Every hazard model must consume foundation outputs rather than
recomputing shared physical quantities.

## Principles

- **Pure Python core** first (numpy/scipy). PySpark only wraps the core for
  distributed execution and Delta publishing.
- **No SQL, no Spark SQL strings.** DataFrame API only.
- **Config-driven** via YAML → Pydantic. No hard-coded thresholds.
- **Medallion**: foundation engines publish to the `foundation.*` schema in
  Unity Catalog (bronze/silver/gold medallion terminology still applies to raw
  ingest → harmonized precursors → publishable outputs, with foundation
  outputs positioned between harmonized silver and hazard gold).
- **Grid/hex aligned** to canonical H3 res 9 (~330 m). Sub-hex targets toward
  ~70 m where feasible for CONUS.
- **Historical + 3 forecast modes** supported by every engine via the Forecast
  Translation Framework.

## Build order

Intentional — earlier engines feed later ones.

1. Terrain Exposure and Shelter
2. Climatology / Anomaly / Event
3. Forecast Translation
4. Land–Surface Energy Balance
5. Atmospheric Moisture / Wetness Regime
6. Precipitation Phase Partitioning
7. Hydrologic State
8. Soil Physical State

---

## 1. Terrain Exposure and Shelter

**Purpose.** Reusable static (or slowly varying) terrain + exposure state for
wind, hydrology, solar energy, snow/ice, flood, and asset models.

**Inputs.** DEM, slope, aspect, land cover, canopy proxy, distance-to-coast,
open-water adjacency, canonical grid, neighbor topology.

**Outputs.**
- `foundation.terrain_elevation`
- `foundation.terrain_slope`
- `foundation.terrain_aspect`
- `foundation.terrain_flow_accumulation`
- `foundation.terrain_topographic_wetness_index`
- `foundation.terrain_relief_position`
- `foundation.terrain_wind_exposure`
- `foundation.terrain_wind_shelter`
- `foundation.terrain_solar_exposure`
- `foundation.terrain_roughness_length`
- `foundation.terrain_land_water_class`
- `foundation.terrain_coastal_exposure`
- `foundation.terrain_open_water_adjacency`

**Core math.**
- slope, aspect from DEM gradient
- `TWI = ln(FA / tan(slope + epsilon))`
- roughness length `z0` from land-cover class
- wind exposure = f(slope, aspect, land cover, coastal exposure)
- wind shelter = bounded inverse of exposure
- solar exposure = f(slope, aspect, latitude proxy, radiation support)
- coastal exposure = `exp(-lambda * distance_to_coast)`

**Consumers.** Wind, Hydrology, Flood, Energy Balance, Wet Snow, Shedding,
Line Slap, Salt Spray, future asset models.

---

## 2. Climatology / Anomaly / Event

**Purpose.** Shared climatology, percentile, anomaly, threshold, and event
segmentation logic. Every hazard gets optional enrichment through this layer.

**Inputs.** Historical harmonized forcings, hazard/state outputs, calendar
metadata, grid IDs.

**Outputs.**
- `foundation.climatology_monthly`
- `foundation.climatology_seasonal`
- `foundation.percentile_surfaces`
- `foundation.anomaly_surfaces`
- `foundation.threshold_surfaces`
- `foundation.event_segments`
- `foundation.return_period_proxy`
- `foundation.extreme_event_counts`

**Core math.**
- Monthly climatology: `mu_m(x) = mean(X(x,t) | month(t)=m)`
- Anomaly: `A(x,t) = X(x,t) - mu_m(x)`
- Z anomaly: `Z(x,t) = (X(x,t) - mu_m(x)) / sigma_m(x)`
- Empirical percentile: `p(x,t) = rank(X(x,t)) / N`
- Threshold exceedance: `I_tau(x,t) = 1[X(x,t) > tau(x)]`
- Event segmentation: start when `I_tau` 0→1, end when 1→0 with configurable
  gap tolerance. Events carry `event_id`, start, end, duration, max/cumulative
  intensity, antecedent state, recovery period.

**Consumers.** Every hazard + any engine needing anomaly/threshold/event
semantics.

---

## 3. Forecast Translation

**Purpose.** One shared forecast ingestion, horizon alignment, and
state-initialization layer. All four temporal modes flow through here.

**Inputs.** Historical state, short/medium/long-term forcing, ensemble members,
canonical grid.

**Outputs.**
- `foundation.forecast_forcing_short_term`
- `foundation.forecast_forcing_medium_term`
- `foundation.forecast_forcing_long_term`
- `foundation.forecast_horizon_index`
- `foundation.forecast_state_initialization`
- `foundation.forecast_ensemble_metadata`
- `foundation.forecast_quality_summary`

**Required per-row fields.** `forecast_issue_time`, `forecast_valid_time`,
`forecast_horizon_hours`, `forecast_horizon_days`, `ensemble_member`,
`scenario_type`, `forcing_source`, `grid_cell_id`, `hex_id`, `quality_flag`.

**Modes.**
1. `historical_mode` — historical harmonized forcing
2. `short_term_forecast_mode` — deterministic / high-res forecast forcing
3. `medium_term_forecast_mode` — deterministic or ensemble-ready
4. `long_term_planning_mode` — climatology / anomaly scenarios / seasonal outlook

**Ensemble probability.** `P(H > h*) = (1/M) sum_m 1[H_m > h*]`

**Consumers.** Every hazard + Hydrology, Energy, Moisture, Phase frameworks.

---

## 4. Land–Surface Energy Balance

**Purpose.** Shared surface-energy and surface-temperature states for thermal,
drought, snow/ice, shedding, phase, and frost/thaw models.

**Inputs.** T_min/max/mean, radiation, humidity/VPD, wind, land cover, terrain
solar exposure, snow/ice state (when available), hydrologic wetness state.

**Outputs.**
- `foundation.energy_surface_temperature_proxy`
- `foundation.energy_net_radiation_proxy`
- `foundation.energy_solar_warming_support`
- `foundation.energy_melt_thaw_support`
- `foundation.energy_drying_energy_support`
- `foundation.energy_evaporative_demand`
- `foundation.energy_reference_et_proxy`
- `foundation.energy_freeze_thaw_transition_energy`

**Core math.**
- `T_mean = 0.5 * (T_min + T_max)`, `DeltaT = T_max - T_min`
- `R_net = f(Rad, albedo_proxy, cloud/humidity proxy)`
- `T_surface = T_mean + a1*Rad_norm + a2*solar_exposure - a3*wind_cooling - a4*wetness_cooling`
- `E_dry = f(Rad, VPD, T_surface, wind)`
- `M_thaw = f(T_surface > 0, Rad, warming_rate)`
- `ET0 = f(T_mean, Rad, VPD/RH, wind)`

**Consumers.** Thermal, Drought, Ice, Wet Snow, Shedding, Line Slap, Frost
Heave, Hydrology (for ET0).

---

## 5. Atmospheric Moisture / Wetness Regime

**Purpose.** Shared wetness, humidity persistence, time-of-wetness, condensation,
and wet-dry cycling states.

**Inputs.** RH (min/max/mean), specific humidity, precipitation, temperature,
radiation, VPD, wind, energy surface-temperature proxy.

**Outputs.**
- `foundation.moisture_time_of_wetness`
- `foundation.moisture_wetness_indicator`
- `foundation.moisture_wet_dry_cycles`
- `foundation.moisture_humidity_persistence`
- `foundation.moisture_condensation_favorability`
- `foundation.moisture_surface_retention`
- `foundation.moisture_drying_rate_proxy`

**Core math.**
- Wetness indicator: `W = 1 if RH >= RH_thr OR P > P_thr else 0`
- Time of wetness: `TOW_k(t) = sum_{i=0}^{k-1} W(t-i)`
- Wet-dry cycle count: transitions of `W` over k-window
- Condensation favorability: `f(RH, T_air - T_surface, wind, radiation)`
- Drying rate: `f(VPD, radiation, wind, T_surface)`

**Consumers.** Corrosion, Wet-Dry Cycling, Ice, Wet Snow, Shedding, Drought,
Thermal.

---

## 6. Precipitation Phase Partitioning

**Purpose.** Shared precipitation phase outputs for winter hazards, hydrology,
flood, snow, ice, and rain-on-snow.

**Inputs.** Precipitation, T_min/max/mean, humidity, elevation, surface
temperature proxy, forecast forcing.

**Outputs.**
- `foundation.phase_liquid_fraction`
- `foundation.phase_snow_fraction`
- `foundation.phase_freezing_rain_support`
- `foundation.phase_wet_snow_support`
- `foundation.phase_mixed_precip_support`
- `foundation.phase_rain_on_snow_support`
- `foundation.phase_near_freezing_precipitation`

**Core math.**
- `f_liq = logistic(a * (T_mean - T_phase))`, `f_snow = 1 - f_liq`
- `f_mixed` high when T range crosses freezing
- `FR = f_liq * near_surface_freezing_support * wetness_support`
- `WS = f_snow * near_freezing_band * high_humidity_support`
- `ROS = f_liq * antecedent_snow_state`
- `P_nf = P * near_freezing_band`

**Consumers.** Ice, Wet Snow, Shedding, Line Slap, Flood, Hydrology, Frost
Heave.

---

## 7. Hydrologic State

**Purpose.** Shared surface-water and shallow-subsurface states for saturation,
drought, flood, frost heave, underground moisture, vegetation instability.

**Inputs.** P, T, radiation, VPD/RH, SSURGO soil properties (AWC, Ksat,
drainage, texture), slope, flow accumulation, TWI, forecast forcing.

**Outputs.**
- `foundation.hydro_effective_precipitation`
- `foundation.hydro_infiltration_capacity`
- `foundation.hydro_actual_infiltration`
- `foundation.hydro_surface_runoff`
- `foundation.hydro_drainage`
- `foundation.hydro_soil_storage`
- `foundation.hydro_soil_saturation`
- `foundation.hydro_flow_concentration`
- `foundation.hydro_ponding`
- `foundation.hydro_shallow_groundwater_proxy`
- `foundation.hydro_wetness_persistence`
- `foundation.hydro_antecedent_precipitation`
- `foundation.hydro_climatic_water_deficit`

**Core math.**
- `S(t+1) = S(t) + I(t) - ET0(t) - Drain(t) + L_net(t)`
- `R = max(0, P - I_cap)` adjusted by slope and saturation
- `P_eff = P - R`
- `I = min(P_eff, I_cap)`
- `Drain = k_drain * S` clipped to `[0, S]`
- `Sat = S / AWC` clipped to `[0, 1]` unless oversaturation modeled
- `L_net = eta * sum_j w_ij * (S_j - S_x)` bounded for stability
- `Flow = R * FlowAccum`
- `GW = f(Sat, drainage, wetness_persistence, restrictive_depth)`
- `W_p,k = rolling_mean(Sat, k)`
- `CWD = max(0, ET0 - P_eff)`

**Consumers.** Soil Saturation, Drought, Flood, Frost Heave, Underground
Moisture, Vegetation Instability, Corrosion (via wetness persistence).

---

## 8. Soil Physical State

**Purpose.** Shared soil material state proxies for shrink/swell, frost heave,
foundation instability, underground moisture, drought impact.

**Inputs.** SSURGO texture/drainage/permeability/AWC/restrictive depth,
shrink-swell class (or mock), hydrologic soil state, energy freeze/thaw,
terrain wetness.

**Outputs.**
- `foundation.soil_storage_capacity`
- `foundation.soil_drainage_limitation`
- `foundation.soil_restrictive_layer_support`
- `foundation.soil_shrink_swell_support`
- `foundation.soil_frost_susceptibility`
- `foundation.soil_frozen_state_support`
- `foundation.soil_moisture_cycle_amplitude`
- `foundation.soil_foundation_instability_support`
- `foundation.soil_underground_moisture_exposure`

**Core math.**
- `DL = f(drainage_class, permeability, restrictive_depth)`
- `FS = f(texture, saturation, freeze_thaw_support)`
- `SS = f(clay proxy, moisture_cycle_amplitude)`
- `FZ = f(T_surface/soil temp proxy, saturation, duration below freezing)`
- `FI = f(saturation, DL, SS, FS)`
- `UME = f(saturation, GW, ponding, DL)`

**Consumers.** Frost Heave, Soil Saturation, Drought, Underground Asset
Moisture, Pole/Foundation Instability (future), Vegetation Instability
(future).
