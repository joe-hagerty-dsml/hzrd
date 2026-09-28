"""Geographic geometry for a north-up raster window in EPSG:4326.

Both of the platform's raster readers -- ``sources.elevation`` (USGS 3DEP)
and ``sources.landcover`` (MRLC NLCD) -- request an image for a lon/lat box
and then need to know where each pixel centre falls in order to bin pixels
into H3 cells. That geometry is identical for both and lives here so a fix
to it cannot apply to one reader and not the other.

The window is assumed north-up: row 0 is the northern edge, column 0 the
western edge, which is what both an ArcGIS ``exportImage`` and a WMS
``GetMap`` return for a 4326 bbox.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

_KM_PER_DEG_LAT = 110.57
_M_PER_DEG_LON_EQ = 111320.0


@dataclass(frozen=True)
class RasterWindow:
    """A raster and the geographic box it covers.

    ``values`` is indexed ``[row, col]`` with row 0 on the northern edge.
    The dtype is left to the caller: elevation uses float64 metres, land
    cover uses uint8 palette indices.
    """

    values: np.ndarray
    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float

    @property
    def shape(self) -> tuple[int, int]:
        """``(rows, cols)``."""
        return self.values.shape

    def pixel_size_m(self) -> tuple[float, float]:
        """Metres per pixel as ``(dx, dy)`` at the window's mid-latitude."""
        rows, cols = self.values.shape
        mid = math.radians((self.max_lat + self.min_lat) / 2.0)
        dx = (self.max_lon - self.min_lon) / cols * _M_PER_DEG_LON_EQ * math.cos(mid)
        dy = (self.max_lat - self.min_lat) / rows * _KM_PER_DEG_LAT * 1000.0
        return dx, dy

    def pixel_centres(self) -> tuple[np.ndarray, np.ndarray]:
        """Latitudes (north to south) and longitudes (west to east) of centres."""
        rows, cols = self.values.shape
        lat = self.max_lat - (np.arange(rows) + 0.5) * (
            self.max_lat - self.min_lat
        ) / rows
        lon = self.min_lon + (np.arange(cols) + 0.5) * (
            self.max_lon - self.min_lon
        ) / cols
        return lat, lon
