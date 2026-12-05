# hazard-platform

**Physics-first spatio-temporal hazard modeling for utility infrastructure.**

[![ci](https://github.com/joe-hagerty-dsml/hzrd/actions/workflows/ci.yml/badge.svg)](https://github.com/joe-hagerty-dsml/hzrd/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/downloads/)
[![license](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![code style](https://img.shields.io/badge/style-ruff-261230.svg)](https://github.com/astral-sh/ruff)

A modular Python platform that turns weather forcing + terrain + asset
geometry into per-cell, per-day **hazard indices** for the conditions that
actually damage overhead lines and poles — wind, ice, wet snow, drought,
soil saturation, corrosion, thermal stress, snow shedding, and line slap.

The platform is built in three layers so the shared physics (rolling
windows, climatology, ET, phase partitioning, soil-water balance, …) is
computed **once**, in one place, and every hazard model consumes it.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue)](https://www.python.org)
[![Tests](https://img.shields.io/badge/tests-1555%20collected-brightgreen)](#testing)
[![v1.0.0](https://img.shields.io/badge/release-v1.0.0-purple)](https://github.com/raptorx-dev-1/hzrd/releases/tag/v1.0.0)

---

## What's in v1.0.0

- **All 7 Level 1 cross-cutting frameworks** activated (spatial topology &
  geometry, temporal state & memory, multi-scale resolution, observation /
  remote-sensing fusion, uncertainty & confidence, data assimilation, table
  contracts & QA).
- **All 8 Level 2 foundation engines** producing canonical `foundation.*`
  tables (terrain, climatology, forecast, hydrology, energy balance,
  moisture, phase, soil state).
- **16 Level 3 hazard models** consuming the foundation — no duplicated
  physics, every model stamps a `confidence_score` from
  `foundation.uncertainty`.
- **Visualization surface** (`hazard_platform.viz.interactive`) — Plotly
  figures that work in notebooks, web apps, and standalone HTML.
- **End-to-end demos** that run every hazard on a small H3 grid and render
  a self-contained HTML viz suite.
- **3,196 test functions** across foundation, hazards, schemas, sources,
  validation and integration suites.

---

## Architecture

Three layers, one direction of dependency: hazards consume engines,
engines consume frameworks, frameworks consume nothing in the project.

```mermaid
flowchart TD
    L3["**Level 3 — Hazard Models** (10)\nwind · drought · ice · wet snow · soil saturation\nthermal · corrosion · snow shedding · line slap · flood"]
    L2["**Level 2 — Foundation Engines** (8)\nterrain · climatology · forecast · hydrology\nenergy balance · moisture · phase · soil state"]
    L1["**Level 1 — Cross-cutting Frameworks** (7)\nspatial · temporal · resolution · remote sensing\nuncertainty · assimilation · tables / QA"]
    L3 --> L2 --> L1
```

| Layer | What it does | Where it lives |
|---|---|---|
| **L1 — Frameworks** | Shared infra: H3 grids, CRS, neighbor graphs, rolling windows, ensemble propagation, multi-source fusion, mass conservation, table envelopes. | `src/hazard_platform/foundation/{spatial,temporal,resolution,remote_sensing,uncertainty,assimilation,_base}/` |
| **L2 — Engines** | Canonical physics. Each engine emits `foundation.*` tables consumed by every hazard that needs that physics. | `src/hazard_platform/foundation/{terrain,climatology,forecast,hydrology,energy_balance,moisture,phase,soil_state}/` |
| **L3 — Hazards** | Per-hazard pipelines that combine engine outputs + asset attributes into a daily index with confidence. | `src/hazard_platform/hazards/<name>/` |

Outputs flow Bronze (raw) → Silver (harmonized) → **Foundation** → **Hazards (Gold)** through the medallion architecture, all on the canonical H3 res-9 (~330 m) grid with daily timestamps.

For depth, see the architecture docs:

- [`docs/architecture/foundational_engines.md`](docs/architecture/foundational_engines.md) — engine inputs / outputs / math
- [`docs/architecture/dependency_graph.md`](docs/architecture/dependency_graph.md) — mermaid DAG of every dependency
- [`docs/architecture/run_order.md`](docs/architecture/run_order.md) — pipeline execution order
- [`docs/architecture/table_contracts.md`](docs/architecture/table_contracts.md) — canonical spatial / temporal / metadata envelope every table carries
- [`docs/architecture/repo_structure.md`](docs/architecture/repo_structure.md) — target tree
- [`docs/architecture/refactor_plan.md`](docs/architecture/refactor_plan.md) — per-hazard refactor plan
- [`docs/architecture/migration_plan.md`](docs/architecture/migration_plan.md) — phase-by-phase migration plan

---

## The 16 hazard models

| # | Hazard | Pipeline | Output index | What it captures |
|---|---|---|---|---|
| 1 | **Wind** | `WindHazardPipeline` | `hazard_index` | Sustained + gust loading, surface roughness, marine exposure |
| 2 | **Drought** | `DroughtHazardPipeline` | `drought_hazard_index` | CWD + SPEI z-score, shrink-swell soil-foundation coupling |
| 3 | **Ice** | `IceHazardPipeline` | `ice_hazard_index` | Freezing-rain opportunity, near-freezing precip, icing efficiency |
| 4 | **Wet Snow** | `SnowHazardPipeline` | `snow_hazard_index` | Sticky-snow regime, density baseline, retention |
| 5 | **Soil Saturation** | `SoilHazardPipeline` | `hazard_index` | Daily soil-water balance, runoff/infiltration, exceedance |
| 6 | **Thermal** | `ThermalHazardPipeline` | `thermal_hazard_index` | Heat / cold stress, diurnal cycling, DD-based fatigue |
| 7 | **Corrosion** | `CorrosionHazardPipeline` | `corrosion_hazard_index` | Time-of-wetness, chloride + sulfur loading, wet-dry cycles |
| 8 | **Snow Shedding** | `SnowSheddingSupportPipeline` | `snow_shedding_support_index` | Temperature/radiation/wind trigger, load instability, retention loss |
| 9 | **Line Slap** | `LineSlapSupportPipeline` | `line_slap_support_index` | Recent-release, asymmetric loading, dynamic excitation, rebound |
| 10 | **Flood Support** | `FloodHazardPipeline` | `flood_hazard_index` | Rain + snowmelt water input, runoff generation, terrain routing, ponding |
| 11 | **Frost Heave Support** | `FrostHeaveHazardPipeline` | `frost_heave_hazard_index` | Freezing front, ice lensing at moderate freezing rates, snow insulation, spring thaw weakening |
| 12 | **Wet-Dry Cycling** | `WetDryHazardPipeline` | `wet_dry_hazard_index` | Amplitude-weighted moisture-swing fatigue, shrink-swell strain, desiccation cracking with infiltration feedback |
| 13 | **Salt Spray** | `SaltSprayHazardPipeline` | `salt_spray_hazard_index` | Whitecap aerosol source (~U^3.4), onshore-direction gate, wind-stretched transport, ESDD + flashover; emits the chloride field Corrosion consumes |
| 14 | **Wind-Induced Fatigue** | `WindFatigueHazardPipeline` | `wind_fatigue_hazard_index` | Aeolian vibration: Strouhal shedding in a 1-7 m/s band, turbulence suppression (rough terrain *protects*), endurance-limited Miner damage. Gales are harmless |
| 15 | **Thermal Sag** | `ThermalSagHazardPipeline` | `thermal_sag_hazard_index` | IEEE-738 conductor heat balance -> thermal elongation -> catenary sag -> ground-clearance violation. Wind is *protective*; geometry decides violations |
| 16 | **Galloping Support** | `GallopingHazardPipeline` | `galloping_hazard_index` | Ice-shape-driven aerodynamic instability: glaze eccentricity, Den Hartog margin (*non-monotonic* in ice load - heavy rime is safer than light glaze), crosswind excitation band, span-scaled amplitude, phase contact. Consumes **both** the Wind and Ice golds |

Every hazard stamps `confidence_score` from the foundation uncertainty
framework and carries the full canonical envelope (run id, model version,
config version, processing timestamp, source forcing, mode, …).

---

## Quick start

### Install

```bash
git clone git@github.com:raptorx-dev-1/hzrd.git
cd hzrd
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

### Run a single hazard on a 50-cell RI grid

```bash
.venv/bin/python examples/render_demo.py --n-cells 50 --n-days 120
```

Writes a small Wind + Drought demo (10 standalone Plotly HTML files +
index) to `examples/demo_outputs/`. Open `index.html` in a browser.

### Run **all 16 hazards** end-to-end and render the full viz suite

```bash
.venv/bin/python examples/generate_all_hazards.py --n-cells 60 --n-days 60
```

Produces, in `examples/demo_outputs/all_hazards/`:

- **10 × 4 per-hazard figures** — choropleth (mean), time series, distribution, dashboard
- **`multi_hazard_compare.html`** — all 10 indices on one time axis
- **`index.html`** — grouped link directory

Open `examples/demo_outputs/all_hazards/index.html` in a browser to drive
through the 9 models. All outputs are self-contained (`plotly.js` loaded
from CDN), so you can open them on any machine.

### Run a foundation framework job

Each Level 1 / Level 2 piece has a runnable dev harness under `jobs/`:

```bash
# Multi-scale resolution: build the source -> hex apportionment crosswalk
python -m jobs.run_foundation_resolution \
    --domain-config configs/domain/rhode_island.yaml --demo-downscale

# Remote-sensing fusion: run a 2-sensor NDVI fusion over the domain
python -m jobs.run_foundation_remote_sensing \
    --domain-config configs/domain/rhode_island.yaml --demo-observations

# Spatial topology + geometry: emit the 15 foundation.spatial_* tables
python -m jobs.run_foundation_spatial \
    --domain-config configs/domain/rhode_island.yaml
```

---

## Visualization

`hazard_platform.viz.interactive` provides the Plotly surface every demo
uses:

```python
from hazard_platform.viz import interactive as viz
from hazard_platform.hazards.wind.pipeline import WindHazardPipeline

gold = WindHazardPipeline().run(met_df, support_df)

fig = viz.choropleth(gold, value_col="hazard_index", aggregate="mean")
fig = viz.time_series(gold, value_cols=["hazard_index"],
                      confidence_col="confidence_score")
fig = viz.hazard_dashboard(gold, value_col="hazard_index")  # map + ts + dist
fig = viz.multi_hazard_compare(
    {"wind": wind_gold, "drought": drought_gold},
    value_col_by_hazard={"wind": "hazard_index",
                          "drought": "drought_hazard_index"},
)
```

A small Reflex app starter (web UI shell that consumes the same surface)
lives in [`examples/apps/reflex_starter/`](examples/apps/reflex_starter/).

---

## Repository layout

```
hzrd/
├── src/hazard_platform/
│   ├── foundation/                # L1 frameworks + L2 engines
│   │   ├── _base/                 #   canonical envelope + base classes
│   │   ├── spatial/               # L1: topology, CRS, overlays, neighbors
│   │   ├── temporal/              # L1: rolling, events, persistence, lags
│   │   ├── resolution/            # L1: source<->hex apportionment, conservation
│   │   ├── remote_sensing/        # L1: ingestion, QA masks, compositing, fusion
│   │   ├── uncertainty/           # L1: ensembles, propagation, confidence
│   │   ├── assimilation/          # L1: Kalman-like + confidence blend
│   │   ├── terrain/               # L2: elevation, slope, exposure
│   │   ├── climatology/           # L2: long-term normals + anomalies
│   │   ├── forecast/              # L2: forecast envelope + horizons
│   │   ├── hydrology/             # L2: soil water balance, CWD, runoff
│   │   ├── energy_balance/        # L2: surface energy, ET0, melt, drying
│   │   ├── moisture/              # L2: TOW, wet-dry cycles, retention
│   │   ├── phase/                 # L2: rain vs snow vs freezing rain
│   │   └── soil_state/            # L2: drainage, restrictive layer, shrink-swell
│   ├── hazards/                   # L3: 16 hazard models
│   │   ├── wind/  drought/  ice/  snow/  soil/
│   │   ├── thermal/  corrosion/
│   │   ├── snow_shedding/  line_slap_support/
│   ├── viz/                       # Plotly viz surface (choropleth, dashboard, …)
│   ├── features/                  # precursor builders (5E/5G support tables)
│   ├── schemas/                   # PySpark schema registry
│   ├── spatial/                   # legacy spatial helpers + domain builder
│   └── cli.py                     # `hazard-platform` CLI entry point
├── jobs/                          # dev harnesses for every L1/L2/hazard
├── configs/
│   ├── catalog/                   # Unity Catalog (adanexpr_glade_p) descriptors
│   ├── domain/                    # domain bounding boxes (e.g. rhode_island.yaml)
│   ├── foundation/                # one YAML per L1 framework / L2 engine
│   └── hazards/                   # one YAML per hazard model
├── docs/architecture/             # spec, dependency DAG, table contracts, …
├── examples/
│   ├── render_demo.py             # wind + drought demo
│   ├── generate_all_hazards.py    # *** all 16 hazards + multi-hazard compare
│   ├── render_spinup_windows.py   # trailing-window spin-up: before/after
│   ├── demo_outputs/              # generated HTML (open index.html)
│   ├── notebooks/                 # exploratory + presentation notebooks
│   ├── apps/reflex_starter/       # minimal Reflex web app
│   └── charts/                    # static chart exports
└── tests/
    ├── unit/                      # foundation/, hazards/, schemas/, …
    └── integration/               # end-to-end pipeline tests
```

---

## Configuration

Every framework, engine, and hazard is config-driven via YAML files
validated by Pydantic models. The catalog defaults to
`adanexpr_glade_p` (Databricks Unity Catalog) but the path is config —
nothing hard-codes the catalog name.

```
configs/catalog/adanexpr_glade_p.yaml      # default catalog + 10 schemas
configs/domain/rhode_island.yaml           # default domain (RI-mocked)
configs/foundation/<framework_or_engine>.yaml
configs/hazards/<hazard>.yaml
configs/pipelines/foundation.yaml          # engine registry
```

---

## Testing

```bash
# Full test collection (~1.5k tests)
pytest --co -q

# Foundation layer only (fast, ~1s)
pytest tests/unit/foundation/ -q

# A specific hazard
pytest tests/unit/test_wind*.py -q

# Integration: end-to-end pipelines
pytest tests/integration/ -q
```

| Suite | Approximate count |
|---|---|
| `tests/unit/` hazards + schemas | 1,497 |
| `tests/unit/foundation/` | 574 (spatial, temporal, resolution, remote sensing, uncertainty, engines) |
| `tests/unit/sources/` | 448 |
| `tests/unit/validation/` | 244 |
| `tests/unit/viz/` | 167 |
| `tests/integration/` | 146, end-to-end pipelines per hazard |
| `tests/unit/` other (sensitivity, cumulative, core, orchestration) | 120 |
| **Platform total** | **3,196 test functions in 224 files** |

Counted statically, so the figure does not move with how much of the
geospatial stack happens to be installed. Collected test *cases* are higher,
because many of these are parametrized.

---

## Maturity & known limits

- **Pipelines are pure pandas/numpy.** Outputs are
  `dict[str, pd.DataFrame]`; jobs write parquet. The Spark/Delta publish
  path to `adanexpr_glade_p` is the largest remaining roadmap item.
- **Assimilation** ships the Kalman + confidence-blend kernels but no
  full assimilation-cycle pipeline yet.
- **`ingest_raster`** is the one foundation entry point that is still a
  documented `NotImplementedError` — it needs rioxarray + real granules.
  Everything else operates on already-loaded frames.
- **Topographic / terrain-exposure downscaling** corrections are
  intentionally deferred (need a real high-res DEM source); nearest /
  bilinear / lapse-rate are implemented and tested.

---

## How to extend

- **New hazard.** Add `src/hazard_platform/hazards/<name>/` following an
  existing hazard's layout (`config.py`, `kernels.py`, `pipeline.py`,
  `schemas.py`). Consume foundation engines for shared physics, never
  reimplement them. Add a `configs/hazards/<name>.yaml`. Register
  schemas via the `schemas` registry. Add unit + integration tests.
- **New foundation engine or framework.** Drop a subpackage under
  `src/hazard_platform/foundation/` and follow the activation pattern
  used in `spatial/`, `resolution/`, `remote_sensing/`: `config.py` +
  `schemas.py` + `contracts.py` (auto-register tables) + module kernels
  + `pipeline.py` + a `jobs/run_foundation_<name>.py` dev harness.

The one-way dependency rule is **`foundation/` never imports from
`hazards/` or `features/`**.

---

## License & contributing

Internal raptorx-dev-1 project. See `pyproject.toml` for dependencies
and the architecture docs above for design rationale before opening a PR.

## Documentation

| Document | Covers |
|---|---|
| [Getting started](docs/getting-started.md) | Install, run a state, inspect the gold layer |
| [User guide](docs/user-guide.md) | Kernels, pipeline, configuration, validation |
| [Physical reference](docs/theory.md) | Every hazard model, with citations |
| [Acceptance tests](docs/uat.md) | Scenarios traced to automated tests |
| [Development lifecycle](docs/sdlc.md) | Branching, verification, release policy |
| [Contributing](CONTRIBUTING.md) | Development setup and the three gates |
| [Changelog](CHANGELOG.md) | Version history |

Runnable: [`01_hazard_kernels.ipynb`](examples/notebooks/01_hazard_kernels.ipynb)

## The suite

Four libraries that compose, plus two that feed them:

```
        filt ──────────────┬──────────────┐
   (numerics, backends)    │              │
                        nodal           firm
                   (price scenarios) (generation scenarios)
                           └──────┬───────┘
                                  ▼
                                 arb
                        (storage dispatch)

        hzrd ─────────────▶ rsk
   (hazard indices)    (asset & portfolio risk)
```

| Repository | Role |
|---|---|
| [`filt`](https://github.com/joe-hagerty-dsml/filt) | state-space filtering, scoring rules, tail estimation, array backends |
| [`nodal`](https://github.com/joe-hagerty-dsml/nodal) | multi-ISO price forecasting and benchmark harness |
| [`firm`](https://github.com/joe-hagerty-dsml/firm) | coherent probabilistic renewable generation forecasting |
| [`arb`](https://github.com/joe-hagerty-dsml/arb) | degradation-aware battery dispatch and capture-rate backtests |
| [`hzrd`](https://github.com/joe-hagerty-dsml/hzrd) | physics-first spatio-temporal hazard modeling |
| [`rsk`](https://github.com/joe-hagerty-dsml/rsk) | actuarial risk, capital and allocation for energy assets |
