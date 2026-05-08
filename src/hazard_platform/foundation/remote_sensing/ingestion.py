"""Raster / Zarr / NetCDF ingestion (skeleton).

TODO: implement readers for GeoTIFF / COG / NetCDF / HDF5 / Zarr /
Parquet against rioxarray + xarray when first satellite source is wired.
"""

from __future__ import annotations


def ingest_raster(path: str, *, source_product: str):
    raise NotImplementedError("foundation/remote_sensing/ingestion.ingest_raster: TODO")
