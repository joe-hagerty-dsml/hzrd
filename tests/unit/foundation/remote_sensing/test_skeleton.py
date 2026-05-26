"""Sentinel tests for the remote sensing framework (post Phase 5d activation)."""

from __future__ import annotations

import pytest

from hazard_platform.foundation import remote_sensing
from hazard_platform.foundation.remote_sensing import ingestion, schemas, sensors
from hazard_platform.schemas._registry import list_schemas


@pytest.mark.unit
def test_config_defaults() -> None:
    cfg = remote_sensing.RemoteSensingFrameworkConfig()
    assert cfg.cloud_mask_required is True
    assert cfg.default_compositing_window == "8d"
    assert cfg.framework_version == "0.2.0"
    assert len(cfg.products) >= 6


@pytest.mark.unit
def test_4_tables_registered() -> None:
    assert len(schemas.TABLE_SCHEMAS) == 4
    keys = list_schemas("foundation")
    for name in schemas.TABLE_SCHEMAS:
        assert f"foundation.{name}" in keys


@pytest.mark.unit
def test_sensor_registry_lists_master_spec_sources() -> None:
    sources = sensors.list_supported_sensors()
    for required in ["GRIDMET", "PRISM", "ERA5", "GFS", "SMAP", "MODIS",
                     "Landsat", "Sentinel-1", "Sentinel-2", "NLCD"]:
        assert required in sources


@pytest.mark.unit
def test_raster_ingestion_still_deferred() -> None:
    # Raster-file reading is the one explicitly deferred path.
    with pytest.raises(NotImplementedError, match="ingest_raster"):
        ingestion.ingest_raster("/x", source_product="MODIS")
