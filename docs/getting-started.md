# Getting started

From install to per-cell, per-day hazard indices.

## What this produces

A spatio-temporal **gold layer**: for each grid cell and each day, an index in
`[0, 1]` for every hazard that can damage overhead plant — wind loading, ice
and wet-snow accretion, galloping, thermal stress and sag, corrosion, salt
spray, drought, soil saturation, frost heave, flood and tropical cyclone.

The indices are physics-first: dimensional quantities computed from weather,
terrain and asset geometry, then normalized for comparability. They are *not*
fitted to historical outage records, which is deliberate — see
[theory.md](theory.md#design-stance).

## Install

```bash
git clone https://github.com/joe-hagerty-dsml/hzrd.git
cd hzrd
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Requires Python 3.11+. The stack is geospatial and distributed — PySpark,
xarray, geopandas, h3, netCDF4 — so expect a few minutes and a GB or so of
wheels. A container definition is in `docker/`.

Verify:

```bash
pytest tests/unit -q
hazard-platform --help
```

## The data layers

| Layer | Contents | Shape |
|---|---|---|
| **Bronze** | raw source extracts, unmodified | per source |
| **Silver** | harmonized, gridded, quality-flagged forcing | cell × day × variable |
| **Gold** | hazard indices and their components | cell × day × hazard |

Spatial indexing is H3; the resolution is a configuration choice trading
fidelity against volume.

## Run one state

```bash
python -m hazard_platform.orchestration.state_runner --state RI
```

`run_one_state` drives the full chain: source acquisition → silver
harmonization → terrain derivatives → per-hazard kernels → gold tables.
Rhode Island is the usual smoke test because it is small enough to complete on
a laptop.

## Use the kernels directly

Every hazard is a set of pure functions over NumPy arrays, usable without
Spark, Databricks or any pipeline:

```python
import numpy as np
from hazard_platform.hazards.thermal_sag import kernels as ts

t_conductor = ts.conductor_temperature(
    current_a=800.0,
    t_air_c=np.array([35.0, 35.0]),
    wind_mps=np.array([0.5, 4.0]),      # dead calm vs. breeze
    wind_dir_deg=np.array([90.0, 90.0]),
    solar_wm2=np.array([900.0, 900.0]),
)
print(t_conductor)   # the still-air case runs far hotter
```

This is the layer to work at when calibrating, testing an idea, or embedding a
single hazard in another system.

## Configuration

```
configs/
  domain/      spatial and temporal extent, resolution
  hazards/     per-hazard parameters - thresholds, coefficients, windows
  catalog/     table locations and schemas
```

Hazard parameters are **calibration inputs, not constants of nature**. The
shipped values are reasonable starting points; a territory with its own
failure history should fit its own.

## Examples

```bash
python examples/generate_all_hazards.py     # all hazards, rendered visualizations
python examples/validate_physics_conformance.py
jupyter lab examples/notebooks/
```

## Where to go next

| If you want to… | Read |
|---|---|
| Understand the physics | [Physical reference](theory.md) |
| Drive the pipeline | [User guide](user-guide.md) |
| Turn hazard into expected loss | [`rsk`](https://github.com/joe-hagerty-dsml/rsk) |
| Verify behavior yourself | [User acceptance tests](uat.md) |
