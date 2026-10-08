"""NADP Total Deposition (TDep): wet, dry and TOTAL on one 4 km grid.

Source: ``gaftp.epa.gov/castnet/tdep/CURRENT_grids/{variable}-{year}.zip``,
the National Atmospheric Deposition Program's Total Deposition science
committee product.

This exists to close two gaps that :mod:`hazard_platform.sources.nadp` names
explicitly and cannot fill:

1.  **ISO 9223 wants TOTAL deposition, wet plus dry.** NTN measures wet only,
    so the corrosion categories built on it are a floor rather than an
    estimate - and the omission is largest exactly where corrosivity is
    highest, because near a coast chloride arrives mostly as dry-deposited
    sea-salt aerosol. TDep publishes ``cl_tw`` and ``s_tw``.
    How large the dry arm actually is, since the platform used to assert
    "largely dry" near coasts: the dry share of total chloride is **8.4 %**
    across CONUS at the median (p90 18.9 %, max 79.7 %), **20.0 %** within
    25 km of the coast, and 7-8 % beyond 50 km. For sulfur it is **27.6 %**.
    The coastal enrichment is real - roughly a tripling - but dry is the
    minority arm everywhere TDep measures.

2.  **The salt-spray model's dry arm had no observation behind it at all.**
    ``DepositionConfig.max_dry_flux_mg_m2_day`` was scaled by the same factor
    as the wet maximum purely to preserve the model's own partition. TDep
    publishes ``cl_dw``, and ``cl_dwpct`` gives the dry share of the total
    directly, which tests the partition rather than only the magnitude.

What TDep is, and is not
------------------------
**TDep is a measurement-model FUSION, not a measurement.** Wet deposition is
interpolated from NTN measurements; dry deposition comes from CMAQ, bias-
adjusted toward CASTNET where CASTNET observes. So comparing a model against
the dry surface is partly model-against-model, which is a weaker test than the
NTN wet comparison and must be labelled as such wherever it is reported.

It is nonetheless the strongest available reference, and it brackets cleanly
with the one direct measurement. CASTNET's filter pack measures *particulate*
chloride and undersamples the coarse mode that carries most sea-salt mass, so
its dry flux is a hard floor; measured at 74 sites in 2019, TDep dry runs
**3.8x** CASTNET's inland and **13.2x** within 25 km of the coast, the multiple
growing toward the coast exactly as a coarse-mode blindness would predict.
Chloride is also *depleted* relative to sodium in the CASTNET aerosol - a
Cl/Na mass ratio of 0.57 to 0.91 against seawater's 1.80 - because sea-salt
chloride volatilises as HCl, which a particulate filter cannot catch either.
Truth therefore sits at or above TDep, and well above CASTNET.

Georeferencing, verified empirically rather than from the tags
--------------------------------------------------------------
TDep's GeoTIFF carries only ellipsoid parameters in GeoKey 34736 - angular
unit, semi-major axis, inverse flattening - and **not** the projection
parameters that :func:`nadp.assert_georeferencing` checks. That guard
therefore fails on a perfectly well georeferenced TDep grid, so it is not
reused and not bypassed: :func:`assert_tdep_georeferencing` checks the
projection citation instead, and :func:`cross_check_against_ntn` does the real
work by sampling TDep's own wet surface and NADP's NTN wet grid at the same
points. Measured over 74 CASTNET sites in 2019 those two independently
produced surfaces agree to **log-log r = 0.983, median ratio 0.994**. Two
products built by different pipelines landing on the same values at the same
coordinates is positional evidence; a tag is a claim.

The affine convention matches NTN exactly - tie point 33922 is the upper-left
pixel CORNER, pixel size in 33550 - so :class:`nadp.DepositionGrid` samples
these grids unchanged.
"""

from __future__ import annotations

import io
import logging
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from hazard_platform.sources.nadp import (
    KG_HA_YEAR_TO_MG_M2_DAY,
    DepositionGrid,
)

logger = logging.getLogger(__name__)

TDEP_URL = (
    "https://gaftp.epa.gov/castnet/tdep/CURRENT_grids/{variable}-{year}.zip"
)

#: gaftp.epa.gov returns 403 to a request with no User-Agent.
USER_AGENT = "hazard-platform/validation"

#: Chloride. ``_dw`` dry, ``_ww`` wet, ``_tw`` total, ``_dwpct`` dry as a
#: percentage of total. The same suffixes exist for every ion TDep publishes.
CHLORIDE_DRY = "cl_dw"
CHLORIDE_WET = "cl_ww"
CHLORIDE_TOTAL = "cl_tw"
CHLORIDE_DRY_PERCENT = "cl_dwpct"
SODIUM_TOTAL = "na_tw"

#: TOTAL SULFUR, as elemental S. TDep publishes no ``so4_tw``: sulfate exists
#: only as the dry ``so4_dw``, because the total is aggregated over species
#: instead. That is the better input anyway - ISO 9223's ``Pd`` is all
#: sulfur arriving at the surface, and ``s_tw`` already sums SO2 gas and
#: particulate sulfate across wet and dry, which a sulfate grid alone does not.
SULFUR_TOTAL = "s_tw"

#: Elemental sulfur mass -> SO2-equivalent mass, for ISO 9223's sulfur term.
#: One kilogram of S is 64.06/32.06 kilograms of SO2. This is a DIFFERENT
#: conversion from :data:`nadp.SULFATE_TO_SO2`, which starts from the sulfate
#: ion; applying that one to ``s_tw`` would understate sulfur threefold.
SULFUR_TO_SO2 = 64.06 / 32.06

#: Seawater chloride:sodium MASS ratio. Sodium is conservative in sea-salt
#: aerosol while chloride volatilises as HCl, so a measured ratio below this
#: is chloride depletion rather than a different source.
SEAWATER_CL_NA_MASS_RATIO = 1.7995

#: Deposition grids are published in kg/ha/yr, as NTN's are.
GRID_UNIT = "kg/ha/yr"


def assert_tdep_georeferencing(citation: str) -> None:
    """Raise unless the projection citation really is Conus Albers on NAD83.

    This is the weaker half of the check. TDep does not populate the
    projection-parameter GeoKey, so there is nothing numeric to verify here
    and a citation string is only a claim - :func:`cross_check_against_ntn` is
    what actually establishes that the pixels land where they say.
    """
    if "Albers" not in citation:
        raise RuntimeError(
            f"TDep grid is not an Albers projection: {citation[:120]!r}",
        )
    if "North_American_Datum_1983" not in citation and "NAD83" not in citation:
        raise RuntimeError(f"TDep grid is not on NAD83: {citation[:120]!r}")


def fetch_tdep_grid(
    variable: str,
    year: int,
    *,
    cache_dir: Path | None = None,
    url_template: str = TDEP_URL,
    timeout_s: float = 300.0,
) -> DepositionGrid:
    """One annual TDep surface, georeferenced the same way as an NTN grid.

    Args:
        variable: A TDep variable name such as :data:`CHLORIDE_TOTAL`.
        year: Calendar year.
        cache_dir: Where to keep the downloaded archive.
        url_template: Overridable for tests.
        timeout_s: Download timeout.
    """
    cache = None if cache_dir is None else cache_dir / f"{variable}-{year}.zip"
    if cache is not None and cache.exists():
        payload = cache.read_bytes()
    else:
        request = urllib.request.Request(
            url_template.format(variable=variable, year=year),
            headers={"User-Agent": USER_AGENT},
        )
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            payload = response.read()
        if payload[:2] != b"PK":
            raise RuntimeError(
                f"TDep did not return a zip for {variable} {year}: "
                f"{payload[:200]!r}",
            )
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(payload)

    archive = zipfile.ZipFile(io.BytesIO(payload))
    names = [n for n in archive.namelist() if n.lower().endswith(".tif")]
    if not names:
        raise RuntimeError(
            f"no GeoTIFF inside the TDep {variable} {year} archive: "
            f"{archive.namelist()}",
        )
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(io.BytesIO(archive.read(names[0]))) as image:
        tags = getattr(image, "tag_v2", {})
        values = np.array(image, dtype=np.float64)
        pixel = tags.get(33550)
        tie = tags.get(33922)
        assert_tdep_georeferencing(str(tags.get(34737, "")))
    if not pixel or not tie:
        raise RuntimeError(
            f"TDep {variable} {year} GeoTIFF carries no pixel size or tie "
            "point, so it cannot be georeferenced",
        )
    return DepositionGrid(
        values=values, ion=variable, year=year,
        origin_x=float(tie[3]), origin_y=float(tie[4]),
        pixel_size_m=float(pixel[0]),
    )


def cross_check_against_ntn(
    tdep_wet: DepositionGrid,
    ntn_wet: DepositionGrid,
    latitudes: NDArray[np.float64],
    longitudes: NDArray[np.float64],
    *,
    min_log_correlation: float = 0.90,
    ratio_tolerance: float = 0.25,
) -> dict[str, float]:
    """Verify TDep's georeferencing against NADP's own NTN wet grid.

    Two independently produced surfaces of the same physical quantity must
    agree where they are sampled at the same coordinates. If either is
    mis-projected they will not, and - this being the whole point - a
    mis-projection does not raise, it quietly returns Gulf-coast chloride for
    Kansas.

    Compared in logs because deposition spans orders of magnitude and a linear
    correlation would be carried entirely by the handful of coastal cells.

    Returns the measured statistics so a caller can report them rather than
    only assert them.

    Raises:
        RuntimeError: If the surfaces disagree beyond the tolerances, which
            means one of them is not where it claims to be.
    """
    a = tdep_wet.sample_points(latitudes, longitudes)
    b = ntn_wet.sample_points(latitudes, longitudes)
    both = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    if both.sum() < 3:
        raise RuntimeError(
            f"only {int(both.sum())} points fall on both surfaces, which is "
            "too few to verify the georeferencing",
        )
    log_a = np.log(a[both])
    log_b = np.log(b[both])
    correlation = float(np.corrcoef(log_a, log_b)[0, 1])
    median_ratio = float(np.median(a[both] / b[both]))
    stats = {
        "points": float(both.sum()),
        "log_correlation": correlation,
        "median_ratio": median_ratio,
    }
    if correlation < min_log_correlation:
        raise RuntimeError(
            f"TDep and NTN wet deposition correlate at only r = "
            f"{correlation:.3f} over {int(both.sum())} points (need "
            f"{min_log_correlation}); one of the two grids is mis-projected",
        )
    if abs(median_ratio - 1.0) > ratio_tolerance:
        raise RuntimeError(
            f"TDep wet deposition is {median_ratio:.3f}x NTN's in the median "
            f"over {int(both.sum())} points, beyond the {ratio_tolerance} "
            "tolerance; the two should be measuring the same quantity",
        )
    return stats


def mg_m2_day(deposition_kg_ha_year: NDArray[np.float64]) -> NDArray[np.float64]:
    """TDep's kg/ha/yr in the mg/(m^2 day) the hazard models use."""
    return np.asarray(deposition_kg_ha_year, dtype=np.float64) * (
        KG_HA_YEAR_TO_MG_M2_DAY
    )


def sulfur_dioxide_mg_m2_day(
    sulfur_kg_ha_year: NDArray[np.float64],
) -> NDArray[np.float64]:
    """TDep total sulfur as an SO2-equivalent mass, ISO 9223's ``Pd``.

    ``s_tw`` is elemental sulfur, not sulfate, so the stoichiometry differs
    from the NTN path - see :data:`SULFUR_TO_SO2`.
    """
    return (
        np.asarray(sulfur_kg_ha_year, dtype=np.float64)
        * KG_HA_YEAR_TO_MG_M2_DAY * SULFUR_TO_SO2
    )


def chloride_depletion(
    chloride_mass: NDArray[np.float64], sodium_mass: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Fraction of sea-salt chloride missing relative to sodium, in ``[0, 1]``.

    Sodium is conservative in sea-salt aerosol and chloride is not, so the
    shortfall against :data:`SEAWATER_CL_NA_MASS_RATIO` measures how much
    chloride has volatilised as HCl. Zero where the aerosol is fresh, toward 1
    where it is aged. Negative values - more chloride than seawater - are
    clipped to 0, since they mean a non-marine chloride source rather than
    negative depletion.
    """
    cl = np.asarray(chloride_mass, dtype=np.float64)
    na = np.asarray(sodium_mass, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = na * SEAWATER_CL_NA_MASS_RATIO
        depletion = np.where(expected > 0, 1.0 - cl / expected, np.nan)
    return np.clip(depletion, 0.0, 1.0)
