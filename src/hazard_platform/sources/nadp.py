"""NADP measured atmospheric deposition, gridded.

Source: the National Atmospheric Deposition Program's National Trends Network,
published as annual kriged surfaces at
``filelib/maps/NTN/grids/{year}/{ion}_dep_{year}.zip``. Using NADP's own
interpolation rather than rolling one over their site data means the spatial
surface is the program's published product, not something invented here.

This exists because the corrosion model's two dominant drivers were constants.
ISO 9223's dose-response is driven by sulfur and chloride deposition, and the
platform hard-coded both at 2.55 and 0.42 mg/(m^2 day) everywhere, which left the
exposed corrosion rate able to express 3.5 % of the real corrosivity span and no
marine, industrial or urban gradient at all.

The georeferencing, which is where this would go silently wrong
--------------------------------------------------------------
The grids are **USA Contiguous Albers Equal Area Conic on NAD83** (EPSG:5070) -
standard parallels 29.5 and 45.5, latitude of origin 23, central meridian -96 -
read from the GeoTIFF's own keys rather than assumed. A wrong CRS here does not
fail: it silently assigns Gulf-coast chloride to Kansas and still looks like
data, so :func:`assert_georeferencing` checks the projection against the file and
:func:`sample_points` is exercised in tests against known geography.

The tie point in TIFF tag 33922 is the upper-left pixel CORNER, while the
accompanying ``.tfw`` gives the pixel CENTRE - they differ by exactly half a
pixel, 2067.177 m. This reader uses the corner convention and offsets by half a
pixel to reach centres.

What this is NOT: wet deposition only
-------------------------------------
NTN measures **wet** deposition - what precipitation brings down. ISO 9223's
inputs are TOTAL deposition, wet plus dry. So these values are real
measurements that systematically UNDERSTATE total deposition.

**How much, measured rather than asserted.** This module used to say chloride
"arrives largely as dry-deposited sea-salt aerosol" near coasts and sulfur
"largely as dry-deposited SO2". NADP's TDep surfaces say otherwise: the dry
share of total chloride is **8.4 %** across CONUS at the median (p90 18.9 %),
rising to **20.0 %** within 25 km of the coast and settling near 7-8 %
beyond 50 km. For sulfur it is **27.6 %**. So the direction was right - the
omission does grow toward the coast, roughly tripling - and the magnitude was
overstated: dry is the minority arm everywhere TDep measures. (TDep's dry arm
is CMAQ output, so these shares are themselves modelled; see
:mod:`hazard_platform.sources.tdep`.) Dry deposition would come from CASTNET, whose values are
themselves inferred from concentrations rather than measured directly.

Reported categories built on these grids alone should therefore be read as a
floor, not an estimate - which is why
:mod:`hazard_platform.sources.tdep` exists and is tried first. TDep publishes
``cl_tw`` and ``s_tw``, the total deposition ISO 9223 actually specifies;
measured at 3,086 county centroids it runs **1.36x** these wet-only chloride
values and **1.39x** the sulfur, and moves the share of the ISO corrosivity
span the model can express from **8.12 % to 8.91 %**. This module remains the
fallback, and the only direct measurement of the two.
"""

from __future__ import annotations

import io
import logging
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from pyproj import Transformer

logger = logging.getLogger(__name__)

GRID_URL = "https://nadp.slh.wisc.edu/filelib/maps/NTN/grids/{year}/{ion}_dep_{year}.zip"

#: The grids' projection. Verified against the GeoTIFF keys, not assumed.
GRID_CRS = "EPSG:5070"

#: Esri's float32 nodata sentinel. Anything at or below this is outside the
#: interpolated surface, which includes every ocean pixel.
NODATA_BELOW = -1e30

#: kg/ha/yr -> mg/(m^2 day). 1 kg/ha is 100 mg/m^2.
KG_HA_YEAR_TO_MG_M2_DAY = 100.0 / 365.25

#: Sulfate ion mass -> SO2-equivalent mass, for ISO 9223's sulfur term:
#: the sulfur fraction of SO4 (32.06/96.06) times SO2 per unit S (64.06/32.06).
SULFATE_TO_SO2 = (32.06 / 96.06) * (64.06 / 32.06)

#: Ions published as deposition grids and used here.
CHLORIDE = "Cl"
SULFATE = "SO4"


@dataclass(frozen=True)
class DepositionGrid:
    """An annual deposition surface in Albers metres, with its affine."""

    values: NDArray[np.float64]
    ion: str
    year: int
    #: Upper-left pixel CORNER in projected metres.
    origin_x: float
    origin_y: float
    pixel_size_m: float

    @property
    def shape(self) -> tuple[int, int]:
        """``(rows, cols)``."""
        return self.values.shape

    def sample_points(
        self, latitudes: NDArray[np.float64], longitudes: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Nearest-pixel deposition at each lat/lon, NaN outside the surface."""
        transformer = Transformer.from_crs("EPSG:4326", GRID_CRS, always_xy=True)
        xs, ys = transformer.transform(
            np.asarray(longitudes, dtype=np.float64),
            np.asarray(latitudes, dtype=np.float64),
        )
        # Pixel centres sit half a pixel in from the corner tie point.
        cols = np.floor((np.asarray(xs) - self.origin_x) / self.pixel_size_m)
        rows = np.floor((self.origin_y - np.asarray(ys)) / self.pixel_size_m)
        rows_i = rows.astype(int)
        cols_i = cols.astype(int)
        n_rows, n_cols = self.values.shape
        inside = (
            (rows_i >= 0) & (rows_i < n_rows) & (cols_i >= 0) & (cols_i < n_cols)
        )
        out = np.full(rows_i.shape, np.nan, dtype=np.float64)
        picked = self.values[rows_i[inside], cols_i[inside]]
        out[inside] = np.where(picked <= NODATA_BELOW, np.nan, picked)
        return out


def assert_georeferencing(tag_34736: tuple, tag_34737: str) -> None:
    """Raise unless the grid really is Conus Albers on NAD83.

    Guards the failure that would not announce itself. The projection
    parameters are checked individually so a changed datum or a shifted central
    meridian is named rather than lumped into "unexpected CRS".
    """
    if "Albers" not in tag_34737:
        raise RuntimeError(
            f"NADP grid is not an Albers projection: {tag_34737[:120]!r}",
        )
    if "North_American_1983" not in tag_34737 and "NAD83" not in tag_34737:
        raise RuntimeError(
            f"NADP grid is not on NAD83: {tag_34737[:120]!r}",
        )
    expected = {"standard parallel 1": 29.5, "standard parallel 2": 45.5,
                "latitude of origin": 23.0, "central meridian": -96.0}
    present = set(np.round(np.asarray(tag_34736, dtype=np.float64), 6).tolist())
    missing = {
        name: value for name, value in expected.items() if value not in present
    }
    if missing:
        raise RuntimeError(
            f"NADP grid projection parameters do not match Conus Albers "
            f"(EPSG:5070); missing {missing}. A shifted projection silently "
            f"relocates every deposition value.",
        )


def fetch_deposition_grid(
    ion: str,
    year: int,
    *,
    cache_dir: Path | None = None,
    url_template: str = GRID_URL,
    timeout_s: float = 300.0,
) -> DepositionGrid:
    """One annual wet-deposition grid, in kg/ha, with its georeferencing checked."""
    cache = None if cache_dir is None else cache_dir / f"nadp_{ion}_dep_{year}.zip"
    if cache is not None and cache.exists():
        payload = cache.read_bytes()
    else:
        url = url_template.format(ion=ion, year=year)
        with urllib.request.urlopen(url, timeout=timeout_s) as response:
            payload = response.read()
        if payload[:2] != b"PK":
            raise RuntimeError(
                f"NADP did not return a zip for {ion} {year}: {payload[:200]!r}",
            )
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(payload)

    archive = zipfile.ZipFile(io.BytesIO(payload))
    names = [n for n in archive.namelist() if n.lower().endswith(".tif")]
    if not names:
        raise RuntimeError(
            f"no GeoTIFF inside the NADP {ion} {year} archive: "
            f"{archive.namelist()}",
        )
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(io.BytesIO(archive.read(names[0]))) as image:
        tags = getattr(image, "tag_v2", {})
        values = np.array(image, dtype=np.float64)
        pixel = tags.get(33550)
        tie = tags.get(33922)
        assert_georeferencing(tags.get(34736, ()), str(tags.get(34737, "")))
    if not pixel or not tie:
        raise RuntimeError(
            f"NADP {ion} {year} GeoTIFF carries no pixel size or tie point, so "
            "it cannot be georeferenced",
        )
    return DepositionGrid(
        values=values, ion=ion, year=year,
        origin_x=float(tie[3]), origin_y=float(tie[4]),
        pixel_size_m=float(pixel[0]),
    )


def chloride_mg_m2_day(deposition_kg_ha_year: NDArray[np.float64]) -> NDArray[np.float64]:
    """Chloride wet deposition in ISO 9223's units."""
    return np.asarray(deposition_kg_ha_year, dtype=np.float64) * KG_HA_YEAR_TO_MG_M2_DAY


def sulfur_dioxide_mg_m2_day(
    sulfate_kg_ha_year: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Sulfate wet deposition as an SO2-equivalent mass, ISO 9223's ``Pd``.

    ISO 9223's sulfur term is specified as SO2 deposition, while NTN measures
    the sulfate ion, so the mass is converted through sulfur: a kilogram of
    SO4 carries 0.334 kg of S, which corresponds to 0.667 kg of SO2.
    """
    return (
        np.asarray(sulfate_kg_ha_year, dtype=np.float64)
        * KG_HA_YEAR_TO_MG_M2_DAY * SULFATE_TO_SO2
    )
