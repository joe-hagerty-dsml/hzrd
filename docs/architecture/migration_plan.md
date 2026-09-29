# Migration Plan

Ordered sequence from today's 6-domain-parity + 5E–5H state to the
foundation-first target. Each step is a reviewable commit (or small set of
commits) with a clear checkpoint.

## Phase A — Plan + skeleton (this phase)

**Checkpoint A1.** Architecture docs landed.
- `docs/architecture/foundational_engines.md`
- `docs/architecture/dependency_graph.md`
- `docs/architecture/refactor_plan.md`
- `docs/architecture/table_contracts.md`
- `docs/architecture/repo_structure.md`
- `docs/architecture/migration_plan.md`
- `docs/architecture/run_order.md`

**Checkpoint A2.** Skeleton landed.
- `src/hazard_platform/foundation/` package with 8 engine subpackages
- `_base/` ABCs (`FoundationEngine`, `FoundationEnginePipeline`)
- Empty `config.py`, `kernels.py`, `pipeline.py`, `schemas.py`, `contracts.py`
  per engine (with `NotImplementedError` stubs)
- `jobs/run_foundation_*.py` stubs
- `configs/foundation/*.yaml` empty scaffolds

Review gate: architecture signoff before engine math lands.

## Phase B — Build engines (one per commit set)

Execution order matches build-order dependency. Each engine:

1. Implement kernels (pure numpy) + unit tests
2. Implement schemas + register in `foundation.<table>`
3. Implement pipeline (Spark wrapper)
4. Implement job entrypoint
5. Integration test on Rhode Island mocked domain
6. Update `docs/architecture/foundational_engines.md` with any deviations

**B1 — Terrain Exposure & Shelter.** Static; simplest physics; unblocks
wind + hydrology + energy.

**B2 — Climatology / Anomaly / Event.** Needed by every hazard for anomaly
enrichment; no upstream deps.

**B3 — Forecast Translation.** Standardizes all forecast modes; blocks every
engine that consumes forecast forcing.

**B4 — Land–Surface Energy Balance.** Depends on Terrain + Forecast.

**B5 — Atmospheric Moisture / Wetness.** Depends on Energy + Forecast.

**B6 — Precipitation Phase Partitioning.** Depends on Energy + Moisture +
Forecast.

**B7 — Hydrologic State.** Depends on Terrain + Energy + Phase + Forecast.

**B8 — Soil Physical State.** Depends on Hydrology + Energy.

## Phase C — Refactor existing hazards

One hazard per commit set. For each hazard:

1. Identify duplicated logic against `refactor_plan.md`
2. Swap to foundation API calls
3. Delete the duplicated code (do not keep dead copies)
4. Update hazard config YAML to drop moved thresholds
5. Update hazard tests (integration tests continue to pass)
6. Add dependency-wiring test verifying the hazard calls the expected
   foundation modules (`tests/integration/test_foundation_to_hazard_wiring.py`)

Order:
- **C1 — Wind Loading** (Terrain + Climatology + Forecast)
- **C2 — Thermal Stress** (Energy + Climatology + Forecast)
- **C3 — Atmospheric Corrosion** (Moisture + Terrain + Climatology + Forecast)
- **C4 — Ice Accretion** (Phase + Moisture + Energy + Forecast + Climatology)
- **C5 — Wet Snow Accretion** (Phase + Moisture + Energy + Terrain + Forecast)
- **C6 — Snow Shedding Support** (Energy + Moisture + Forecast, consumes Wet Snow + Ice)
- **C7 — Line Slap Support** (Terrain + Forecast, consumes Shedding + Wet Snow + Ice + Wind)
- **C8 — Drought + Soil Saturation** (Hydrology + Energy + Soil + Climatology + Forecast)

## Phase D — Cleanup + validation

Phase D was left open while Phase E proceeded, even though Phase E's own
precondition below says "only after Phase D passes". D1, D3 and D5 were closed
retrospectively; what follows records what was actually found, because "gate
passed" and "gate was never run" look identical in a checklist.

**D1 — DONE.** `tests/integration/test_no_duplicated_logic.py`. The duplication
it found was not a handful of stragglers: **`sigmoid` was defined in all sixteen
hazard kernel modules and `min_max_normalize` in sixteen as well**, and the
copies had diverged — four distinct `sigmoid` bodies and five distinct
`min_max_normalize` bodies. Two of the `sigmoid` variants are not bitwise equal
(a two-branch stable form against the plain one), so hazards were computing
their indices with materially different code while appearing to share a
function name. Both forms now live in `foundation/numerics/kernels.py` as
`logistic` and `logistic_stable`, each hazard delegates to the one it shipped
with, and 192 bitwise comparisons confirm no output moved. 32 duplicated
definitions removed.

The test keeps two separate guards, because one is not enough: a body-hash scan
with a ≥3-statement threshold catches copied logic generally, but a re-inlined
`sigmoid` is only two statements and slips under it — which is exactly how the
sixteen copies looked. So the primitives additionally get a structural check
that their body *is* a delegation. What remains duplicated is listed in the
test's `ALLOWED` map with a reason each, and a stale-entry check stops that map
becoming a permanent excuse.

**D2 — DONE.** The Rhode Island pipeline runs end to end and is exercised by the
suite and by all nine dashboards.

**D3 — DONE.** `configs/domain/conus.yaml` plus
`tests/integration/test_conus_smoke.py`. Two things the config records rather
than hides: it runs at **H3 res 5, not 9** (res 9 over CONUS is ~80 million
cells before any met is joined), and `state_fips` is `"00"` — not a real FIPS
code — because the field is single-valued and CONUS is not one state, so
anything keying off it will fail visibly instead of silently running as
whichever state looked plausible. The grid builds: 55,338 cells in 0.6 s.

**D4 — DONE.** `README.md` carries the architecture and run order.

**D5 — DONE.** `databricks.yml` now defines `foundation_static`,
`foundation_climatology_rebuild` and `foundation_daily_core`, bundled and
ordered as `docs/architecture/run_order.md` specifies, with the 3c→3h task DAG
encoded in `depends_on` and validated by
`tests/integration/test_databricks_bundle.py`.

**Carried forward, not done.** The `jobs/run_foundation_*.py` scripts these jobs
invoke are development harnesses: each synthesizes its silver-shaped inputs from
the mock generators instead of reading the silver Unity Catalog tables, and
writes parquet rather than Delta. Deploying the bundle therefore gives you
scheduled jobs that compute on mock inputs. Replacing the input assembly with a
Spark read and the write with `hazard_platform.catalog.publisher` is per-script
and remains open, as does sub-hex (~70 m) targeting and the assimilation engine,
which is still a skeleton.

## Phase E — Remaining hazards (after refactor complete)

Only after Phase D passes:
- Flood Support — **DONE** (`hazards/flood/`, `gold.grid_daily_flood`)
- Frost Heave — **DONE** (`hazards/frost_heave/`,
  `gold.grid_daily_frost_heave`). Consumes energy_balance, soil_state,
  hydrology, phase and terrain; built panelized from the start.
- Wet-Dry Cycling — **DONE** (`hazards/wet_dry/`,
  `gold.grid_daily_wet_dry`). Amplitude-resolved cyclic fatigue;
  distinct from Corrosion's binary surface counter and from
  Drought's one-directional dryness. Built panelized from the start.
- Salt Spray / Marine Aerosol — **DONE** (`hazards/salt_spray/`,
  `gold.grid_daily_salt_spray`). A *support* model: consumes the Wind
  hazard gold and emits the chloride deposition field Corrosion
  consumes, superseding the static `exp(-lambda*d)` salt-spray term in
  `features.corrosion_support.marine_support_builder`.
- Wind-Induced Fatigue Support — **DONE** (`hazards/wind_fatigue/`,
  `gold.grid_daily_wind_fatigue`). A *support* model consuming the Wind
  hazard gold. Scores aeolian vibration, which is worst at LOW steady
  winds, so it is close to uncorrelated with Wind Loading and inverts
  that model's roughness sign.
- Thermal Sag Support — **DONE** (`hazards/thermal_sag/`,
  `gold.grid_daily_thermal_sag`). A *support* model consuming the Wind
  hazard gold. Computes an IEEE-738-shaped conductor heat balance, so
  wind is PROTECTIVE here - the third distinct sign on wind across the
  three wind-consuming hazards.
- Galloping Support — **DONE** (`hazards/galloping/`,
  `gold.grid_daily_galloping`). A *support* model and the only hazard
  consuming TWO parent golds: it needs the Wind gold for sustained site
  speed and the Ice gold for the deposit that makes the conductor section
  unstable. Without ice, onset is identically zero. Its central claim is
  that galloping is an ice SHAPE problem, not an ice MASS one: the Den
  Hartog margin is non-monotonic in ice load, so a heavy rime deposit is
  safer than a light glaze one and the Ice hazard index ranks these cells
  the wrong way round. It also carries a *fourth* distinct sign on wind -
  an excitation BAND, so a gale is safer than a moderate breeze.

These consume foundations from the start — no retrofit needed.

## Rollback strategy

Each phase commits to `refactor/foundational-engines`. If a phase breaks
existing tests materially, revert the last commit and address.
`main` stays green at the pre-refactor baseline until the branch merges.

## Assumptions and limitations

- Assumes existing `schemas/_registry.py` can accept `foundation.<name>` keys
  without modification; verify in B1 and patch if needed.
- Assumes Rhode Island mock generator covers forcing variables needed by all
  eight engines; extend as gaps are discovered.
- CONUS-scale runs are not a Phase A–D goal; only a compile-and-smoke-test
  gate at D3.
- No SSURGO / high-resolution DEM plumbing in Phase B; those land when
  terrain/soil engines migrate from mock to real sources (out of scope here).
- Foundation outputs initially ~H3 res 9; sub-hex (~70 m) targeting is a
  follow-up after Phase E.
