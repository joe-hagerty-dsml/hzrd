# hzrd container

Runs the whole `hazard-platform` stack on **real source data** for one or more
states, end-to-end, in a self-contained Docker container. Initial scope is
**Rhode Island at 70 m hex (H3 res-10)** consuming gridMET 4 km met as its
real upstream; DEM / NLCD / SSURGO / NHD / MODIS / Sentinel-2 / SMAP / NADP
readers are the next planned phase. Per-hazard support frames currently come
from the existing mock generators so all 9 hazards run.

## What it does, per run

1. Resolve `--state RI` (or any other US state code) to a bounding box.
2. Build the **canonical fine hex grid** for that bbox at the requested H3
   resolution (default auto-picked from state area; RI defaults to res-10).
3. Pull **gridMET** (4 km daily met) over the bbox + date range from the
   University of Idaho THREDDS server, server-side clipped, into the
   container cache volume.
4. Apportion 4 km gridMET → 70 m hex using the platform's resolution
   crosswalk (`foundation.resolution`) so every hex inherits the value of
   its enclosing gridMET cell.
5. Materialize per-hazard support frames (terrain / soils / land cover
   / coast) from the existing mock generators.
6. Run **every applicable hazard pipeline** (Wind, Drought, Ice, Wet Snow,
   Soil Saturation, Thermal, Corrosion) on the joined real-met +
   mocked-support frame.
7. Write each gold table as **parquet** under `/out/<STATE>/<hazard>.parquet`
   and (optionally) render the per-hazard Plotly HTML viz suite under
   `/out/<STATE>/viz/`.

## Image

Base: `mambaorg/micromamba`. Conda-forge installs the geo stack
(GDAL / PROJ / rasterio / xarray / netCDF4 / geopandas / shapely / h3-py),
then pip installs `hazard-platform` editable from the bundled source.
Final image is ~2 GB.

## Build, run, teardown

```bash
# Build the image (one-off; ~15 min on first build).
make -f docker/Makefile build

# Default run: RI, last 30 days of 2020, ~440k 70 m hex cells.
make -f docker/Makefile run

# Tune the date window:
make -f docker/Makefile run STATE=RI DAYS=14 END_DATE=2020-12-31

# Run multi-state batch:
make -f docker/Makefile run-multi STATES=PA,KY,RI,VA DAYS=30

# Drop into an interactive shell with the image's geo stack:
make -f docker/Makefile shell

# Remove the image + both named volumes (cache + outputs):
make -f docker/Makefile teardown
```

Direct `docker run` form (when you don't want Make):

```bash
docker run --rm \
    -v hzrd-cache:/cache \
    -v "$(pwd)/out:/out" \
    hzrd:latest \
    --state RI --days 30 --end-date 2020-12-31
```

## Volumes

| Path | Purpose | Survives teardown? |
|---|---|---|
| `/cache` | Downloaded source artefacts (gridMET NetCDFs, future DEM/NLCD/...). Keyed by `(source, bbox, year, variable)` so re-runs skip re-downloads. | No — removed by `make teardown`. |
| `/out` | Per-state output: `RI/<hazard>.parquet` + `RI/viz/*.html`. | Yes if mounted from the host (`-v $(pwd)/out:/out`); no if you used the `hzrd-out` named volume. |

## CLI flags

```
--state RI               state code (single)
--states PA,KY,RI,VA     state codes (multi)
--days 30                history depth (days back from --end-date)
--end-date 2020-12-31    inclusive end date
--h3-resolution 10       override the auto-picked H3 resolution
--max-cells 5000         cap the grid (for fast smoke tests)
--no-viz                 skip HTML rendering
--cache-dir /custom      override the cache root inside the container
```

## What's "real" vs "mocked" today

| Layer | Status |
|---|---|
| gridMET 4 km daily met | **Real** (THREDDS at climatologylab.org) |
| Canonical 70 m hex grid | Built deterministically from state bbox |
| 4 km → 70 m apportionment | **Real** (Phase 5c resolution framework, mass-conserving) |
| Per-hazard physics (every kernel) | **Real** |
| Terrain (elevation, slope) | Mocked — DEM reader in the next phase |
| Land cover / NLCD class | Mocked — NLCD reader in the next phase |
| Soil texture / drainage | Mocked — SSURGO reader in the next phase |
| Coastal distance | Mocked — NHD reader in the next phase |
| Vegetation observations (NDVI) | Not used yet — MODIS / Sentinel-2 readers in the next phase |
| Soil moisture observations (SMAP) | Not used yet — SMAP reader in the next phase |
| Corrosion chemistry (NADP) | Constant — NADP reader in the next phase |

## Caching

The first call to a state warms the cache (gridMET NetCDFs land under
`/cache/gridmet/<sha1>.nc`). Subsequent runs over the same bbox + date
window are I/O-free for source data. The cache is content-addressed by a
deterministic hash of `(source, variable, year, bbox)`, so changing the
bbox or date range produces a new cache key.

## Limits & known wrinkles

- gridMET goes back to **1979**; the planet-side date validity matches
  that range. The container defaults to a window in 2020 because that's
  the last full year of stable retrospective data.
- Per-pipeline RAM is ~4 GB for **RI × 30 days × 70 m hex × one hazard**
  (≈ 13 M cell-days × 40 columns × 8 bytes). All 7 hazards in sequence
  on a single host need ~6–8 GB free.
- For multi-state batches with the larger states (CA, TX), the auto H3
  resolution drops to res-7 or res-8 to keep pandas viable. Override
  with `--h3-resolution 10` once the Spark/Delta publish path lands.
