"""Sensor / product registry (skeleton)."""

from __future__ import annotations


def list_supported_sensors() -> list[str]:
    """Master-spec source list, advertised here for reference only."""
    return [
        "GRIDMET", "PRISM", "ERA5", "ERA5-Land",
        "GFS", "GEFS",
        "SMAP",
        "MODIS",
        "Landsat",
        "Sentinel-1", "Sentinel-2",
        "USGS_3DEP", "USGS_NHD", "USGS_3DHP",
        "NLCD", "SSURGO",
        "NADP",
    ]
