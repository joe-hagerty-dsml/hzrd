# Per-Hazard Refactor Plan

For each existing hazard, this doc lists:

- **Stays** — logic that remains hazard-specific
- **Moves** — logic that migrates into a foundational engine
- **Calls** — which foundation APIs the refactored hazard will consume

Applies to all 6 parity hazards + 5F/5H recent additions + drought.

---

## 1. Wind Loading (`hazards/wind/`)

**Stays.** Dynamic pressure, gust-adjusted wind, vector decomposition, wind
exposure hazard index scoring.

**Moves.**
- Roughness / z0 lookup → `foundation/terrain/`
- Coastal exposure decay → `foundation/terrain/`
- Directional shelter logic → `foundation/terrain/`
- Climatology/anomaly for wind percentiles → `foundation/climatology/`
- Forecast horizon / ensemble handling → `foundation/forecast/`

**Calls.**
- `terrain_roughness_length`, `terrain_wind_exposure`, `terrain_wind_shelter`,
  `terrain_coastal_exposure`
- Climatology/anomaly surfaces keyed on wind variables
- Forecast forcing for wind + horizon metadata

---

## 2. Thermal Stress (`hazards/thermal/`)

**Stays.** Hot/cold threshold logic, thermal cycling intensity, chronic fatigue
accumulation, hazard index scoring.

**Moves.**
- Surface temperature proxy compute → `foundation/energy_balance/`
- Net radiation proxy → `foundation/energy_balance/`
- Solar warming → `foundation/energy_balance/`
- Thermal climatology/anomaly → `foundation/climatology/`
- Forecast horizon handling → `foundation/forecast/`

**Calls.**
- `energy_surface_temperature_proxy`, `energy_net_radiation_proxy`,
  `energy_solar_warming_support`
- Thermal climatology/anomaly surfaces
- Forecast forcing for T, Rad

---

## 3. Atmospheric Corrosion (`hazards/corrosion/`)

**Stays.** Chloride loading, sulfur loading, corrosion baseline favorability,
cumulative corrosive exposure, hazard index scoring.

**Moves.**
- Time-of-wetness compute → `foundation/moisture/`
- Wet-dry cycle counting → `foundation/moisture/`
- Surface retention → `foundation/moisture/`
- Coastal/marine exposure decay → `foundation/terrain/`
- Climatology/anomaly → `foundation/climatology/`

**Calls.**
- `moisture_time_of_wetness`, `moisture_wet_dry_cycles`,
  `moisture_surface_retention`
- `terrain_coastal_exposure`
- Chemistry source tables remain consumed directly

---

## 4. Ice Accretion (`hazards/ice/`)

**Stays.** Icing efficiency, icing accumulation support, icing hazard index.

**Moves.**
- Phase partition / freezing-rain support → `foundation/phase/`
- Near-freezing precipitation band → `foundation/phase/`
- Liquid fraction logistic → `foundation/phase/`
- Wetness retention → `foundation/moisture/`
- Surface temperature / melt-thaw support → `foundation/energy_balance/`
- Climatology/anomaly → `foundation/climatology/`
- Forecast ensemble handling → `foundation/forecast/`

**Calls.**
- `phase_freezing_rain_support`, `phase_liquid_fraction`,
  `phase_near_freezing_precipitation`
- `moisture_surface_retention`
- `energy_surface_temperature_proxy`, `energy_melt_thaw_support`

---

## 5. Wet Snow Accretion (`hazards/snow/`)

**Stays.** Radial snow state, snow sticking efficiency, snow density/load
proxy, accumulation hazard index.

**Moves.**
- Wet-snow band / phase → `foundation/phase/`
- Snow fraction → `foundation/phase/`
- Surface retention / wetness → `foundation/moisture/`
- Surface temperature proxy → `foundation/energy_balance/`
- Wind shelter/exposure → `foundation/terrain/`

**Calls.**
- `phase_wet_snow_support`, `phase_snow_fraction`
- `moisture_surface_retention`
- `energy_surface_temperature_proxy`
- `terrain_wind_exposure`, `terrain_wind_shelter`

---

## 6. Snow Shedding Support (`features/snow_shedding/` + `features/snow_shedding_support/`)

**Stays.** Release probability, shedding intensity, retention loss, load
instability support, shedding hazard index.

**Moves.**
- Solar warming / melt-thaw energy → `foundation/energy_balance/`
- Drying rate / surface retention → `foundation/moisture/`
- Climatology/anomaly enrichment → `foundation/climatology/`
- Forecast propagation → `foundation/forecast/`

**Calls.**
- Wet snow + ice hazard outputs (upstream hazards)
- `energy_solar_warming_support`, `energy_melt_thaw_support`
- `moisture_drying_rate_proxy`, `moisture_surface_retention`

---

## 7. Line Slap Support (`features/line_slap_support/` + `features/dynamic_release_support/`)

**Stays.** Asymmetric loading support, rebound opportunity, line slap hazard
index.

**Moves.**
- Wind dynamic / gust propagation handling → via Wind hazard + `foundation/forecast/`
- Terrain exposure/shelter contributions → `foundation/terrain/`
- Climatology/anomaly → `foundation/climatology/`
- Forecast ensembles → `foundation/forecast/`

**Calls.**
- Shedding probability/intensity (upstream)
- Wet Snow + Ice states (upstream)
- Wind dynamic pressure / gust (upstream)
- `terrain_wind_exposure`, `terrain_wind_shelter`

---

## 8. Dryness and Drought (placeholder — verify current module path)

**Stays.** Drought persistence, desiccation favorability, drought hazard index.

**Moves.**
- Climatic water deficit → `foundation/hydrology/`
- Evaporative demand / ET0 → `foundation/energy_balance/`
- Shrink-swell support → `foundation/soil_state/`
- Climatology/anomaly → `foundation/climatology/`

**Calls.**
- `hydro_climatic_water_deficit`, `hydro_soil_saturation`,
  `hydro_effective_precipitation`, `hydro_soil_storage`,
  `hydro_wetness_persistence`
- `energy_evaporative_demand`
- `soil_shrink_swell_support`

---

## 9. Soil Saturation (hazard TBD location)

**Stays.** Saturation hazard thresholds, persistence scoring, asset-support
interpretation.

**Moves.**
- Soil storage dynamics → `foundation/hydrology/`
- Foundation instability aggregation → `foundation/soil_state/`
- Climatology/anomaly → `foundation/climatology/`

**Calls.**
- `hydro_soil_storage`, `hydro_soil_saturation`,
  `hydro_wetness_persistence`, `hydro_surface_runoff`, `hydro_drainage`
- `soil_foundation_instability_support`

---

## Refactor invariants

Regardless of hazard:

1. **No duplicated code** for ET0, phase partition, TOW, wet-dry cycles,
   anomaly/climatology, forecast horizon handling, terrain exposure. Tests
   enforce via the "no-duplicated-function" check (see `table_contracts.md`
   and the validation requirements in the architecture root doc).
2. **All hazards keep their public pipeline signature** so integration tests
   continue to pass; inputs change from raw forcing + support tables to
   foundation outputs + hazard-specific residual inputs.
3. **Schema registry** — hazard output schemas continue to register under
   `gold.*`; foundation outputs register under `foundation.*`.
4. **Config** — hazard YAMLs drop thresholds that now live in foundation
   configs (e.g., phase `T_phase` moves out of `ice_model.yaml` into a
   shared `foundation/phase/config.yaml`).
