"""Sensor / product registry.

:func:`list_supported_sensors` keeps advertising the master-spec source list
for reference. :class:`SensorRegistry` is the activated catalog: it holds the
:class:`SensorProductDescriptor` streams the pipeline knows how to ingest and
fuse, keyed by ``"<sensor>:<product>"``.
"""

from __future__ import annotations

from hazard_platform.foundation.remote_sensing.config import (
    SensorProductDescriptor,
    default_products,
)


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


def _key(sensor: str, product: str) -> str:
    return f"{sensor}:{product}"


class SensorRegistry:
    """``"<sensor>:<product>"`` -> :class:`SensorProductDescriptor` lookup."""

    def __init__(self, products: list[SensorProductDescriptor] | None = None) -> None:
        self._products: dict[str, SensorProductDescriptor] = {}
        for desc in products if products is not None else default_products():
            self.register(desc)

    def register(self, descriptor: SensorProductDescriptor) -> SensorProductDescriptor:
        """Add a sensor/product descriptor; rejects duplicates and bad resolution."""
        key = _key(descriptor.source_sensor, descriptor.source_product)
        if key in self._products:
            raise ValueError(f"sensor/product {key!r} already registered")
        if descriptor.native_resolution_m <= 0:
            raise ValueError(
                f"native_resolution_m must be positive; got {descriptor.native_resolution_m}"
            )
        self._products[key] = descriptor
        return descriptor

    def lookup(self, sensor: str, product: str) -> SensorProductDescriptor:
        """Return the descriptor for ``sensor``/``product`` or raise ``KeyError``."""
        key = _key(sensor, product)
        if key not in self._products:
            raise KeyError(f"sensor/product {key!r} is not registered")
        return self._products[key]

    def descriptors(self) -> list[SensorProductDescriptor]:
        """All registered descriptors, in insertion order."""
        return list(self._products.values())

    def variables(self) -> list[str]:
        """Distinct variables observed across the registered products."""
        seen: dict[str, None] = {}
        for d in self._products.values():
            seen.setdefault(d.variable, None)
        return list(seen)

    def __len__(self) -> int:
        """Number of registered sensor/product streams."""
        return len(self._products)
