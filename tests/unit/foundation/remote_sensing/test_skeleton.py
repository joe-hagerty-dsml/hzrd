"""Sentinel tests for the remote sensing framework skeleton."""

from __future__ import annotations

import pytest

from hazard_platform.foundation import remote_sensing
from hazard_platform.foundation.remote_sensing import (
    compositing,
    ingestion,
    schemas,
    sensors,
)
from hazard_platform.schemas._registry import list_schemas


@pytest.mark.unit
def test_config_defaults() -> None:
    cfg = remote_sensing.RemoteSensingFrameworkConfig()
    assert cfg.cloud_mask_required is True
    assert cfg.default_compositing_window == "8d"


@pytest.mark.unit
def test_4_tables_registered() -> None:
    assert len(schemas.TABLE_SCHEMAS) == 4
    keys = list_schemas("foundation")
    for name in schemas.TABLE_SCHEMAS:
        assert f"foundation.{name}" in keys


@pytest.mark.unit
def test_sensor_registry_lists_master_spec_sources() -> None:
    sources = sensors.list_supported_sensors()
    # A sample of master-spec required sources.
    for required in ["GRIDMET", "PRISM", "ERA5", "GFS", "SMAP", "MODIS",
                     "Landsat", "Sentinel-1", "Sentinel-2", "NLCD"]:
        assert required in sources


@pytest.mark.unit
def test_kernels_raise_not_implemented() -> None:
    with pytest.raises(NotImplementedError, match="ingest_raster"):
        ingestion.ingest_raster("/x", source_product="MODIS")
    with pytest.raises(NotImplementedError, match="composite_window"):
        compositing.composite_window(None, window="8d", method="mean")
