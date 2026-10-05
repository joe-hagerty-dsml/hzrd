"""Pure-numpy terrain derivatives on a 2-D elevation raster.

``foundation.terrain.kernels`` operates on 1-D arrays of *already aggregated*
per-cell values: it takes a slope and an aspect it is handed and blends them
into exposure. This module is the layer underneath it - the mathematics that
turns a digital elevation model into slope, aspect, curvature, ruggedness,
flow and shelter in the first place, at **pixel** scale on a 2-D array.

The split matters because a derivative is only meaningful at the scale it was
taken. Averaging elevation into H3 cells and differencing the cell means
destroys exactly the local relief that drives water and wind: a cell holding a
20 m scarp and a cell on a uniform plain can share a mean elevation, and only
the pixel-scale gradient tells them apart. Every kernel here therefore runs on
the raster, and aggregation into cells happens afterwards, in
:mod:`hazard_platform.sources.dem`.

Index convention
----------------

``z[i, j]`` with **row 0 on the northern edge** (i increases southward) and
column 0 on the western edge, which is what an ArcGIS ``exportImage`` returns
for a 4326 bbox. Spacing is passed as ``dx`` (metres east per column) and
``dy`` (metres north per row) separately and is *never* assumed equal: at 41 N
a degree of longitude is 83 km against 111 km for latitude, so treating
pixels as square biases every gradient toward east-west.

Gradients are reported with respect to **east** and **north**, so ``dzdy`` is
positive uphill-to-the-north even though north is the direction of *decreasing*
row index.

Scale dependence
----------------

Nothing here is scale-free, and the difference is not small. On a 1.1 km box in
inland Rhode Island the same terrain reads:

==============  ===============  ===============
statistic       0.8 m pixels     8 m pixels
==============  ===============  ===============
mean slope      2.61 deg         2.18 deg
p95 slope       11.35 deg        8.77 deg
max slope       56.02 deg        20.73 deg
==============  ===============  ===============

The 56-degree pixel is a real road cut that the 8 m raster cannot represent.
Any value produced here must therefore be reported with the pixel size it was
computed at, which is why :mod:`hazard_platform.sources.dem` stamps
``pixel_size_m`` onto every frame it returns.

Edges
-----

Every kernel uses edge replication (``numpy.pad(mode="edge")``) for its
neighbourhood, which makes the outermost ring of pixels a one-sided estimate.
That is wrong at a *tile* boundary, where the true neighbour exists but was not
requested, so the tiled reader fetches a halo and trims it after differencing
rather than relying on replication. See
:func:`hazard_platform.sources.dem.tile_plan`.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.signal import fftconvolve

__all__ = [
    "D8_OFFSETS",
    "SurfaceDerivatives",
    "aspect_degrees",
    "curvature",
    "d8_flow_accumulation",
    "d8_receivers",
    "eastness",
    "fill_depressions",
    "folded_aspect_degrees",
    "heat_load_index",
    "height_above_nearest_drainage",
    "horizon_angle",
    "horn_gradients",
    "northness",
    "residual_roughness",
    "sky_view_factor",
    "slope_degrees",
    "stream_power_index",
    "surface_derivatives",
    "terrain_ruggedness_index",
    "topographic_position_index",
    "topographic_shelter_sx",
    "topographic_wetness_index",
    "vector_ruggedness_measure",
]

#: Flat-surface sentinel. Aspect is undefined where the gradient vanishes, and
#: a flat pixel must not be allowed to claim a direction - a DEM quantised to
#: centimetres has a great many exactly-flat pixels (water bodies, fill, paved
#: lots) and letting ``arctan2(0, 0) = 0`` stand would pile them all onto due
#: north. Those pixels get NaN and drop out of the circular mean.
FLAT_GRADIENT_EPS = 1e-12

#: ``(di, dj)`` for the eight D8 neighbours, ordered E, SE, S, SW, W, NW, N, NE.
#: ``di`` is a row step, so ``+1`` is southward.
D8_OFFSETS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1),
)


def _pad(z: np.ndarray) -> np.ndarray:
    return np.pad(z, 1, mode="edge")


def horn_gradients(
    z: np.ndarray, dx: float, dy: float,
) -> tuple[np.ndarray, np.ndarray]:
    """East and north gradients by Horn's 3x3 method.

    Horn (1981) weights the eight neighbours 1-2-1 along each axis rather than
    taking a bare central difference, which is what ArcGIS, GDAL and GRASS all
    report as "slope". The smoothing is the point on real lidar: a central
    difference on a 1 m DEM is dominated by the vegetation and noise in the
    two pixels it happens to touch, while the weighted form uses six.

    Returns ``(dzdx, dzdy)`` in metres per metre, positive for ground rising
    to the east and to the north respectively.
    """
    if dx <= 0 or dy <= 0:
        raise ValueError(f"pixel spacing must be positive, got dx={dx}, dy={dy}")
    p = _pad(np.asarray(z, dtype=np.float64))
    nw, n, ne = p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:]
    w, e = p[1:-1, :-2], p[1:-1, 2:]
    sw, s, se = p[2:, :-2], p[2:, 1:-1], p[2:, 2:]
    dzdx = ((ne + 2.0 * e + se) - (nw + 2.0 * w + sw)) / (8.0 * dx)
    # North is the direction of DECREASING row index, so the northern triplet
    # is the positive end. Getting this backwards flips every aspect by 180
    # degrees and silently inverts solar exposure - south-facing slopes would
    # read as the coldest ground in the domain.
    dzdy = ((nw + 2.0 * n + ne) - (sw + 2.0 * s + se)) / (8.0 * dy)
    return dzdx, dzdy


def slope_degrees(dzdx: np.ndarray, dzdy: np.ndarray) -> np.ndarray:
    """Slope magnitude in degrees from east/north gradients."""
    return np.degrees(np.arctan(np.hypot(dzdx, dzdy)))


def aspect_degrees(dzdx: np.ndarray, dzdy: np.ndarray) -> np.ndarray:
    """Downslope azimuth in degrees clockwise from north, NaN where flat.

    0 = north, 90 = east, 180 = south, 270 = west. The downslope direction is
    the negative of the gradient, so a surface falling to the east (elevation
    rising westward, ``dzdx < 0``) reports 90.

    Flat pixels return NaN rather than 0; see :data:`FLAT_GRADIENT_EPS`.
    """
    dzdx = np.asarray(dzdx, dtype=np.float64)
    dzdy = np.asarray(dzdy, dtype=np.float64)
    flat = (np.abs(dzdx) < FLAT_GRADIENT_EPS) & (np.abs(dzdy) < FLAT_GRADIENT_EPS)
    az = np.degrees(np.arctan2(-dzdx, -dzdy)) % 360.0
    return np.where(flat, np.nan, az)


def northness(slope_deg: np.ndarray, aspect_deg: np.ndarray) -> np.ndarray:
    """``sin(slope) * cos(aspect)`` - the north-facing component of the surface.

    Aspect is circular, so it cannot be averaged, differenced or regressed
    against directly: the mean of 350 and 10 degrees is 0, not 180, and a
    linear model fitted on raw azimuth learns that north-northwest is the
    opposite of north-northeast. Northness and :func:`eastness` are the
    Cartesian components of the same information - bounded, linear, safe to
    average over a cell and safe to hand to a regression.

    Weighting by ``sin(slope)`` is deliberate: the aspect of a flat pixel
    carries no physical meaning, and this sends it to zero instead of letting
    it vote at full strength.

    A flat pixel's aspect is NaN, and NaN times ``sin(0)`` is NaN, not 0 - so
    the undefined aspect is substituted before the multiply. Letting it
    propagate would be quietly destructive: these columns are summed per H3
    cell, and a single flat pixel anywhere in a cell would turn that cell's
    mean northness into NaN.
    """
    s = np.deg2rad(np.asarray(slope_deg, dtype=np.float64))
    a = np.deg2rad(np.nan_to_num(np.asarray(aspect_deg, dtype=np.float64), nan=0.0))
    return np.sin(s) * np.cos(a)


def eastness(slope_deg: np.ndarray, aspect_deg: np.ndarray) -> np.ndarray:
    """``sin(slope) * sin(aspect)`` - the east-facing component. See :func:`northness`."""
    s = np.deg2rad(np.asarray(slope_deg, dtype=np.float64))
    a = np.deg2rad(np.nan_to_num(np.asarray(aspect_deg, dtype=np.float64), nan=0.0))
    return np.sin(s) * np.sin(a)


@dataclass(frozen=True)
class SurfaceDerivatives:
    """First and second order surface form at pixel scale.

    ``profile`` and ``plan`` curvature are in units of 1/m; both are zero on a
    flat pixel by construction rather than NaN, because a plane genuinely has
    no curvature (unlike aspect, which genuinely has no value).
    """

    slope_deg: np.ndarray
    aspect_deg: np.ndarray
    northness: np.ndarray
    eastness: np.ndarray
    profile_curvature: np.ndarray
    plan_curvature: np.ndarray
    total_curvature: np.ndarray


def curvature(
    z: np.ndarray, dx: float, dy: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Profile, plan and total curvature by Zevenbergen & Thorne (1987).

    The two curvatures answer different physical questions and a hazard model
    usually wants one specific one:

    * **profile** curvature is taken along the line of steepest descent, so it
      governs whether flow *accelerates* (convex, positive here) or decelerates
      and deposits (concave, negative). It is the term that separates a
      scour site from a fill site on the same slope.
    * **plan** curvature is taken along the contour, so it governs whether
      flow *converges* into a hollow (positive here) or diverges off a nose
      (negative). It is the term that separates a wet swale from a dry spur at
      identical slope, elevation and aspect - which is precisely the variance
      that slope alone cannot explain. Verified against a synthetic valley and
      ridge of equal grade in ``tests/unit/foundation/test_terrain_raster_kernels.py``,
      because the sign is a coin-flip between packages and getting it backwards
      would put the wet cells on the spurs.
    * **total** curvature is the Laplacian, ``-2(D + E)``, kept because it is
      defined on flat ground where the other two are a 0/0 limit.

    Sign convention follows Zevenbergen & Thorne as printed, so positive
    profile curvature is convex-upward. Other packages negate one or both;
    ArcGIS additionally scales by 100. Nothing here is scaled.
    """
    if dx <= 0 or dy <= 0:
        raise ValueError(f"pixel spacing must be positive, got dx={dx}, dy={dy}")
    p = _pad(np.asarray(z, dtype=np.float64))
    nw, n, ne = p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:]
    w, c, e = p[1:-1, :-2], p[1:-1, 1:-1], p[1:-1, 2:]
    sw, s, se = p[2:, :-2], p[2:, 1:-1], p[2:, 2:]

    d_coef = ((w + e) / 2.0 - c) / (dx * dx)
    e_coef = ((n + s) / 2.0 - c) / (dy * dy)
    f_coef = (-nw + ne + sw - se) / (4.0 * dx * dy)
    g_coef = (e - w) / (2.0 * dx)
    h_coef = (n - s) / (2.0 * dy)

    denom = g_coef * g_coef + h_coef * h_coef
    safe = denom > FLAT_GRADIENT_EPS
    dnm = np.where(safe, denom, 1.0)
    profile = np.where(
        safe,
        -2.0 * (d_coef * g_coef**2 + e_coef * h_coef**2
                + f_coef * g_coef * h_coef) / dnm,
        0.0,
    )
    plan = np.where(
        safe,
        2.0 * (d_coef * h_coef**2 + e_coef * g_coef**2
               - f_coef * g_coef * h_coef) / dnm,
        0.0,
    )
    total = -2.0 * (d_coef + e_coef)
    return profile, plan, total


def surface_derivatives(z: np.ndarray, dx: float, dy: float) -> SurfaceDerivatives:
    """Slope, aspect, northness, eastness and all three curvatures in one pass."""
    dzdx, dzdy = horn_gradients(z, dx, dy)
    slope = slope_degrees(dzdx, dzdy)
    aspect = aspect_degrees(dzdx, dzdy)
    profile, plan, total = curvature(z, dx, dy)
    return SurfaceDerivatives(
        slope_deg=slope,
        aspect_deg=aspect,
        northness=northness(slope, aspect),
        eastness=eastness(slope, aspect),
        profile_curvature=profile,
        plan_curvature=plan,
        total_curvature=total,
    )


def terrain_ruggedness_index(z: np.ndarray) -> np.ndarray:
    """Riley's TRI: root-sum-square elevation difference to the 8 neighbours, in metres.

    Reported in metres, not normalised, so it is readable: a TRI of 0.4 m on a
    1 m DEM is a smooth field, 5 m is broken ground. Note that TRI is *not*
    independent of slope - a uniform 30-degree plane has a large TRI with no
    roughness at all. :func:`vector_ruggedness_measure` is the slope-free
    alternative, and the pair is more informative than either alone.
    """
    p = _pad(np.asarray(z, dtype=np.float64))
    c = p[1:-1, 1:-1]
    acc = np.zeros_like(c)
    for di, dj in D8_OFFSETS:
        nb = p[1 + di: 1 + di + c.shape[0], 1 + dj: 1 + dj + c.shape[1]]
        acc += (nb - c) ** 2
    return np.sqrt(acc)


def vector_ruggedness_measure(
    slope_deg: np.ndarray, aspect_deg: np.ndarray, *, window: int = 3,
) -> np.ndarray:
    """Sappington's VRM in [0, 1]: dispersion of the surface normal vectors.

    Each pixel's normal is decomposed into a unit vector, the vectors are
    summed over the window, and the shortfall of the resultant length from the
    count measures how much the normals disagree::

        VRM = 1 - |sum of unit normals| / n

    VRM is orthogonal to slope **by construction**: a uniformly tilted plane,
    however steep, has every normal pointing the same way and scores exactly 0.
    It answers "is this ground broken?" rather than "is this ground tilted?".

    Orthogonal by construction is not the same as uncorrelated in practice, and
    the difference is worth stating plainly: on real terrain rugged ground also
    tends to be steep. Measured per H3 res-9 cell on 3 m lidar near
    Narragansett Bay, VRM still correlates 0.71 with mean slope, and elevation
    and slope together account for 52 % of its variance - leaving 48 % that
    they do not. Compare TRI, where they account for 99.6 %.

    Flat pixels have no aspect (NaN); their normals are vertical regardless of
    azimuth, so NaN aspect is substituted with 0 here, which is exact for a
    zero slope because ``sin(0) = 0`` kills both horizontal components.
    """
    if window < 3 or window % 2 == 0:
        raise ValueError(f"window must be an odd integer >= 3, got {window}")
    s = np.deg2rad(np.asarray(slope_deg, dtype=np.float64))
    a = np.deg2rad(np.nan_to_num(np.asarray(aspect_deg, dtype=np.float64), nan=0.0))
    x = np.sin(s) * np.sin(a)
    y = np.sin(s) * np.cos(a)
    zc = np.cos(s)
    k = (window, window)
    sx = ndimage.uniform_filter(x, size=k, mode="nearest") * window * window
    sy = ndimage.uniform_filter(y, size=k, mode="nearest") * window * window
    sz = ndimage.uniform_filter(zc, size=k, mode="nearest") * window * window
    resultant = np.sqrt(sx * sx + sy * sy + sz * sz)
    return np.clip(1.0 - resultant / float(window * window), 0.0, 1.0)


def _disk_kernel(radius_x_px: float, radius_y_px: float) -> np.ndarray:
    """Boolean neighbourhood that is a circle **on the ground**, not in pixels.

    A square-in-degrees raster has rectangular pixels on the ground - 7.5 m
    east by 10.0 m north at 41 N - so a kernel that is circular in pixel space
    is an ellipse in metres, stretched along the coarser axis. Taking the two
    radii separately keeps the neighbourhood isotropic in metres, which is the
    only frame in which "a 30 m radius" means anything.
    """
    rx, ry = int(np.ceil(radius_x_px)), int(np.ceil(radius_y_px))
    yy, xx = np.mgrid[-ry: ry + 1, -rx: rx + 1]
    k = (xx / max(radius_x_px, 1e-9)) ** 2 + (yy / max(radius_y_px, 1e-9)) ** 2 <= 1.0
    return k.astype(np.float64)


def topographic_position_index(
    z: np.ndarray, *, radius_m: float, dx: float, dy: float, shape: str = "disk",
) -> np.ndarray:
    """TPI: elevation minus the mean elevation of a neighbourhood, in metres.

    Positive on ridges and spurs, negative in valleys and hollows, near zero on
    a uniform slope *at any steepness* - which is the point. Slope says how
    tilted the ground is; TPI says where on the hillslope it sits, and the two
    are close to independent.

    TPI is explicitly multi-scale and the scale changes the answer's meaning: a
    30 m radius finds the ditch beside a road, a 500 m radius finds the hill
    the road is on. Both can matter and neither substitutes for the other, so
    :mod:`hazard_platform.sources.dem` computes several radii and keeps them
    all.

    ``shape="disk"`` uses a circular neighbourhood via FFT convolution, which
    is the conventional definition and is O(N log N) regardless of radius.
    ``shape="square"`` uses a separable box filter: cheaper, directionally
    biased, and only worth it for small radii.
    """
    arr = np.asarray(z, dtype=np.float64)
    if radius_m <= 0:
        raise ValueError(f"radius_m must be positive, got {radius_m}")
    if dx <= 0 or dy <= 0:
        raise ValueError(f"pixel spacing must be positive, got dx={dx}, dy={dy}")
    rx, ry = radius_m / dx, radius_m / dy
    if shape == "square":
        size = (int(2 * round(ry) + 1), int(2 * round(rx) + 1))
        mean = ndimage.uniform_filter(arr, size=size, mode="nearest")
        return arr - mean
    if shape != "disk":
        raise ValueError(f"shape must be 'disk' or 'square', got {shape!r}")
    kernel = _disk_kernel(rx, ry)
    pad_y, pad_x = kernel.shape[0] // 2, kernel.shape[1] // 2
    padded = np.pad(arr, ((pad_y, pad_y), (pad_x, pad_x)), mode="edge")
    total = fftconvolve(padded, kernel, mode="valid")
    return arr - total / kernel.sum()


def residual_roughness(
    z: np.ndarray, *, radius_m: float, dx: float, dy: float,
) -> np.ndarray:
    """RMS of elevation about its own local mean, in metres.

    The local standard deviation of raw elevation is not roughness: on a steady
    20-degree hillside it is large and growing with radius while the surface is
    perfectly smooth. Detrending first - subtracting the local mean, then
    taking the RMS of what is left - measures the departure from the local
    plane, which is what "rough" is meant to mean.

    Note the reach: this is **two** stacked box filters, so a pixel's value
    depends on elevations up to ``2 * radius`` away, not ``radius``. Edge
    replication therefore contaminates twice as deep a border as the other
    neighbourhood kernels here - on a 30-degree plane with a 30 m radius the
    outer ring reads 2.1 m of entirely fictitious roughness against 0.0 in the
    interior. ``SurfaceScales.halo_px`` sizes the tile halo for this kernel
    specifically.
    """
    arr = np.asarray(z, dtype=np.float64)
    if dx <= 0 or dy <= 0:
        raise ValueError(f"pixel spacing must be positive, got dx={dx}, dy={dy}")
    size = (int(2 * round(radius_m / dy) + 1), int(2 * round(radius_m / dx) + 1))
    if min(size) < 3:
        raise ValueError(
            f"radius_m={radius_m} on {dx:.2f}x{dy:.2f} m pixels gives a "
            f"{size} window; it must be at least 3 px on both axes",
        )
    mean = ndimage.uniform_filter(arr, size=size, mode="nearest")
    resid = arr - mean
    return np.sqrt(
        np.maximum(ndimage.uniform_filter(resid * resid, size=size, mode="nearest"), 0.0),
    )


def folded_aspect_degrees(aspect_deg: np.ndarray) -> np.ndarray:
    """McCune & Keon's aspect folded about the NE-SW axis, in [0, 180].

    0 is northeast (coldest, shaded through the afternoon) and 180 is
    southwest (hottest, sunlit when the air is already warm). Folding about
    NE-SW rather than N-S is what makes it monotone in heat load: due east and
    due west share a solar *geometry* but not a temperature, because the
    morning sun lands on dew and the afternoon sun does not.

    Flat pixels (NaN aspect) stay NaN - they have no fold.
    """
    a = np.asarray(aspect_deg, dtype=np.float64)
    return np.abs(180.0 - np.abs(a - 225.0))


def heat_load_index(
    slope_deg: np.ndarray, aspect_deg: np.ndarray, latitude_deg: float | np.ndarray,
) -> np.ndarray:
    """McCune & Keon (2002) heat load index, equation 2 (30-60 N).

    An empirical stand-in for the annual direct-beam radiation load on a
    tilted surface, fitted against a radiation model rather than derived from
    one. It is a *proxy*, in the same sense as
    :func:`hazard_platform.foundation.terrain.kernels.solar_exposure`, but a
    published and fitted one, and unlike that kernel it is monotone in heat
    rather than in solar geometry.

    Flat pixels take the folded aspect of due south (135 deg from the fold),
    because a horizontal surface has no azimuthal preference and the aspect
    terms must not be allowed to swing it.
    """
    s = np.deg2rad(np.asarray(slope_deg, dtype=np.float64))
    folded = folded_aspect_degrees(aspect_deg)
    a = np.deg2rad(np.nan_to_num(folded, nan=135.0))
    lat = np.deg2rad(np.asarray(latitude_deg, dtype=np.float64))
    ln_hli = (
        -1.467
        + 1.582 * np.cos(lat) * np.cos(s)
        - 1.500 * np.cos(a) * np.sin(s) * np.sin(lat)
        - 0.262 * np.sin(lat) * np.sin(s)
        + 0.607 * np.sin(a) * np.sin(s)
    )
    return np.exp(ln_hli)


def horizon_angle(
    z: np.ndarray,
    *,
    dx: float,
    dy: float,
    azimuth_deg: float,
    max_distance_m: float,
    n_steps: int = 24,
) -> np.ndarray:
    """Maximum terrain elevation angle looking toward ``azimuth_deg``, in degrees.

    Walks outward along the azimuth in ``n_steps`` geometric-free (uniform)
    increments to ``max_distance_m`` and keeps the largest
    ``arctan(rise / run)``. Negative where every sample along the ray is below
    the origin pixel - an exposed summit sees the horizon *below* it, and
    clipping that to zero would make a hilltop indistinguishable from a flat
    plain.

    Sampling is nearest-pixel via integer shifts rather than interpolated, so
    at short range on a fine DEM consecutive steps can land on the same pixel.
    That is harmless (a max over duplicates) but it means ``n_steps`` beyond
    ``max_distance_m / pixel`` buys nothing.
    """
    arr = np.asarray(z, dtype=np.float64)
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")
    az = np.deg2rad(azimuth_deg)
    # Unit step in metres: east component sin(az), north component cos(az).
    east, north = np.sin(az), np.cos(az)
    best = np.full(arr.shape, -np.inf)
    for step in range(1, n_steps + 1):
        dist = max_distance_m * step / n_steps
        # float() first: round() on a numpy scalar returns a numpy scalar,
        # which is not a valid slice index.
        dj = round(float(dist * east / dx))
        di = round(float(-dist * north / dy))  # north is decreasing row index
        if di == 0 and dj == 0:
            continue
        shifted = _shift_edge(arr, di, dj)
        best = np.maximum(best, np.degrees(np.arctan((shifted - arr) / dist)))
    return np.where(np.isfinite(best), best, 0.0)


def _shift_edge(arr: np.ndarray, di: int, dj: int) -> np.ndarray:
    """Shift by ``(di, dj)`` so that element ``[i, j]`` holds ``arr[i+di, j+dj]``.

    Out-of-range reads replicate the edge, which understates shelter for
    pixels within ``max_distance`` of the raster boundary: the terrain that
    would have blocked their view was never fetched. The domain-scale caller
    pads its request beyond the state bbox for exactly this reason.
    """
    rows, cols = arr.shape
    i_src = np.clip(np.arange(rows) + di, 0, rows - 1)
    j_src = np.clip(np.arange(cols) + dj, 0, cols - 1)
    return arr[np.ix_(i_src, j_src)]


def sky_view_factor(
    z: np.ndarray,
    *,
    dx: float,
    dy: float,
    max_distance_m: float,
    n_directions: int = 8,
    n_steps: int = 24,
) -> np.ndarray:
    """Fraction of the hemisphere visible from each pixel, in [0, 1].

    ``SVF = mean over directions of (1 - sin(max(horizon, 0)))``, the standard
    discrete form. 1 is an unobstructed plain or summit, 0 a slot canyon.

    SVF is the natural measure of *radiative* confinement - how much sky a
    pixel can lose heat to at night, and how much diffuse light it gets by day
    - so it belongs to frost, dew and cold-pool questions in a way that slope
    and aspect do not reach. It is also the single most expensive kernel here:
    ``n_directions * n_steps`` full-array shifts.
    """
    arr = np.asarray(z, dtype=np.float64)
    if n_directions < 2:
        raise ValueError(f"n_directions must be >= 2, got {n_directions}")
    acc = np.zeros(arr.shape, dtype=np.float64)
    for k in range(n_directions):
        az = 360.0 * k / n_directions
        h = horizon_angle(
            arr, dx=dx, dy=dy, azimuth_deg=az,
            max_distance_m=max_distance_m, n_steps=n_steps,
        )
        acc += 1.0 - np.sin(np.deg2rad(np.maximum(h, 0.0)))
    return np.clip(acc / n_directions, 0.0, 1.0)


def topographic_shelter_sx(
    z: np.ndarray,
    *,
    dx: float,
    dy: float,
    wind_direction_deg: float,
    max_distance_m: float,
    n_steps: int = 24,
) -> np.ndarray:
    """Winstral & Marks' Sx: the upwind horizon angle, in degrees.

    ``wind_direction_deg`` is the direction the wind blows *from*, the
    meteorological convention, so 270 is a westerly and the ray is cast toward
    the west. Positive Sx means terrain rises upwind and the pixel is
    sheltered; negative means the pixel stands above everything upwind and is
    exposed.

    This is the directional complement to
    :func:`hazard_platform.foundation.terrain.kernels.wind_exposure`, which
    infers shelter from the pixel's *own* slope and aspect and therefore cannot
    tell a lee slope from a windward one of the same steepness. Sx looks at the
    terrain that is actually in the way.
    """
    return horizon_angle(
        z, dx=dx, dy=dy, azimuth_deg=wind_direction_deg % 360.0,
        max_distance_m=max_distance_m, n_steps=n_steps,
    )


# --------------------------------------------------------------------------- #
# Surface hydrology
#
# Flow is the one thing on this list that is NOT a local neighbourhood
# operation. Slope at a pixel needs eight neighbours; flow accumulation at a
# pixel needs every pixel that drains to it, which can be a whole watershed and
# can cross any tile boundary you care to draw. Nothing below can be computed
# tile-by-tile, so `sources.dem` runs this group once on a single coarser
# domain-wide raster and says so in the output, rather than quietly stitching
# per-tile answers that would be wrong at every seam.
# --------------------------------------------------------------------------- #


def fill_depressions(
    z: np.ndarray,
    *,
    valid: np.ndarray | None = None,
    epsilon: float = 1e-4,
) -> np.ndarray:
    """Priority-flood depression filling (Barnes et al. 2014), with a tilt.

    A raw DEM is full of pits: real ones (kettle ponds, quarries) and spurious
    ones (noise, bridges that dam the channel beneath them, buildings sitting
    in a floodplain). D8 routing on an unfilled DEM terminates at every one of
    them, so flow accumulation collapses into thousands of tiny disconnected
    basins and the drainage network never forms. Filling first is not optional
    - it is the difference between a flow map and confetti.

    ``epsilon`` adds a monotone tilt across each filled flat so that routing
    has a direction to follow instead of a plateau to stall on. It is a
    tie-breaker, not a physical gradient: 1e-4 m accumulated across a 100-pixel
    flat raises the far end by 1 cm.

    ``valid`` marks cells that participate. Invalid cells (ocean, no-data) act
    as **outlets** - water reaching them has left the domain - which is the
    opposite of treating them as walls. Walling off the sea would make every
    coastal basin a closed depression and fill the whole coastal plain up to
    its lowest inland saddle.
    """
    arr = np.asarray(z, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"expected a 2-D raster, got shape {arr.shape}")
    rows, cols = arr.shape
    mask = np.ones(arr.shape, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    if mask.shape != arr.shape:
        raise ValueError(f"valid shape {mask.shape} != raster shape {arr.shape}")

    filled = np.where(mask, np.inf, arr)
    closed = ~mask

    # Seeds: the raster border, plus anything touching an invalid cell. Both
    # are places where water demonstrably leaves.
    seed = np.zeros(arr.shape, dtype=bool)
    seed[0, :] = seed[-1, :] = True
    seed[:, 0] = seed[:, -1] = True
    if not mask.all():
        seed |= ndimage.binary_dilation(~mask, structure=np.ones((3, 3), bool))
    seed &= mask
    if not seed.any():
        return arr.copy()

    heap: list[tuple[float, int]] = []
    flat_z = arr.ravel()
    flat_filled = filled.ravel()
    flat_closed = closed.ravel()
    for idx in np.flatnonzero(seed.ravel()):
        flat_filled[idx] = flat_z[idx]
        flat_closed[idx] = True
        heap.append((float(flat_z[idx]), int(idx)))
    heapq.heapify(heap)

    push, pop = heapq.heappush, heapq.heappop
    while heap:
        level, idx = pop(heap)
        i, j = divmod(idx, cols)
        for di, dj in D8_OFFSETS:
            ni, nj = i + di, j + dj
            if ni < 0 or ni >= rows or nj < 0 or nj >= cols:
                continue
            nidx = ni * cols + nj
            if flat_closed[nidx]:
                continue
            flat_closed[nidx] = True
            raised = level + epsilon
            value = flat_z[nidx] if flat_z[nidx] > raised else raised
            flat_filled[nidx] = value
            push(heap, (value, nidx))
    return np.where(mask, filled, arr)


def d8_receivers(
    z: np.ndarray, *, dx: float, dy: float, valid: np.ndarray | None = None,
) -> np.ndarray:
    """Flat index of each cell's steepest-descent D8 neighbour.

    A cell with no lower neighbour - a true outlet, a border cell, or anything
    left flat after filling - receives *itself*, which makes the receiver array
    a forest of self-rooted trees and lets :func:`d8_flow_accumulation` and
    :func:`height_above_nearest_drainage` terminate without special cases.

    Descent is ranked by drop divided by **true metric distance**, not by raw
    drop. On a raster whose pixels are 83 m east by 111 m north, ranking by
    drop alone sends flow north-south far too often: the northern neighbour is
    a third further away, so it wins on drop while losing on gradient.
    """
    arr = np.asarray(z, dtype=np.float64)
    rows, cols = arr.shape
    mask = np.ones(arr.shape, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    flat_index = np.arange(rows * cols).reshape(rows, cols)

    best_grad = np.zeros(arr.shape, dtype=np.float64)
    receiver = flat_index.copy()
    for di, dj in D8_OFFSETS:
        dist = float(np.hypot(dj * dx, di * dy))
        nb_z = _shift_edge(arr, di, dj)
        nb_idx = _shift_edge(flat_index.astype(np.float64), di, dj).astype(np.int64)
        nb_valid = _shift_edge(mask.astype(np.float64), di, dj) > 0.5
        # A shift that replicates the edge makes a border cell its own
        # neighbour; the gradient is then 0 and it cannot win, so no explicit
        # border test is needed.
        grad = (arr - nb_z) / dist
        take = (grad > best_grad) & nb_valid & mask
        best_grad = np.where(take, grad, best_grad)
        receiver = np.where(take, nb_idx, receiver)
    return receiver


def d8_flow_accumulation(receiver: np.ndarray, *, weights: np.ndarray | None = None) -> np.ndarray:
    """Upslope contributing cell count, including the cell itself.

    Accumulated by topological peeling (Kahn): repeatedly take every cell whose
    donors have all been accounted for, push its total to its receiver, and
    decrement. The iteration count is the length of the longest flow path in
    cells, and each iteration is one vectorised pass over the current frontier
    only - which is what makes this tractable in numpy where the textbook
    "sort by elevation and loop" is a multi-million-iteration Python loop.

    Self-receiving outlets are their own donors, so they are excluded from the
    in-degree count; otherwise every outlet would wait forever on itself and
    the peel would stall with the whole network unprocessed.
    """
    recv = np.asarray(receiver, dtype=np.int64).ravel()
    n = recv.size
    acc = (
        np.ones(n, dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64).ravel().copy()
    )
    if acc.size != n:
        raise ValueError(f"weights size {acc.size} != receiver size {n}")

    moves = recv != np.arange(n)
    indeg = np.bincount(recv[moves], minlength=n)
    frontier = np.flatnonzero(indeg == 0)
    done = 0
    while frontier.size:
        done += frontier.size
        src = frontier[moves[frontier]]
        if src.size:
            dst = recv[src]
            np.add.at(acc, dst, acc[src])
            np.add.at(indeg, dst, -1)
            frontier = dst[indeg[dst] == 0]
            # A receiver can be fed by several cells in one sweep; keep it once.
            frontier = np.unique(frontier)
        else:
            frontier = np.array([], dtype=np.int64)
    if done < n:
        raise RuntimeError(
            f"flow routing left {n - done} of {n} cells unprocessed, which means "
            "the receiver graph contains a cycle - fill_depressions must run first",
        )
    return acc.reshape(np.asarray(receiver).shape)


def topographic_wetness_index(
    flow_accumulation: np.ndarray,
    slope_deg: np.ndarray,
    *,
    cell_area_m2: float,
    cell_width_m: float,
    epsilon: float = 1e-3,
) -> np.ndarray:
    """``ln(a / tan(beta))`` with ``a`` the specific catchment area in m.

    ``a = FA * cell_area / cell_width``: area per unit contour width, which is
    what Beven & Kirkby's index is defined on. The 1-D kernel in
    :mod:`hazard_platform.foundation.terrain.kernels` takes ``flow_accumulation``
    in "arbitrary units" and is fed a synthesised proxy; this one takes a routed
    cell count and converts it to metres, so the result is comparable between
    domains and between resolutions.

    Note what that means for scale: halving the pixel size doubles ``cell_width``
    while quartering ``cell_area``, so the same hillside reports a TWI lower by
    ``ln 2``. TWI is only ever interpretable within one resolution.
    """
    fa = np.maximum(np.asarray(flow_accumulation, dtype=np.float64), 1.0)
    a = fa * cell_area_m2 / cell_width_m
    tan_beta = np.tan(np.deg2rad(np.asarray(slope_deg, dtype=np.float64))) + epsilon
    return np.log(a / tan_beta)


def stream_power_index(
    flow_accumulation: np.ndarray,
    slope_deg: np.ndarray,
    *,
    cell_area_m2: float,
    cell_width_m: float,
    epsilon: float = 1e-6,
) -> np.ndarray:
    """``ln(a * tan(beta))`` - erosive power of concentrated flow.

    The product where TWI takes the quotient, so it peaks where a large
    catchment meets a steep slope: the gully heads and channel reaches that
    scour, undercut a pole foundation or wash out an access road. Wetness and
    stream power are near-mirror images in the aspect of slope they reward,
    which is why both are kept.
    """
    fa = np.maximum(np.asarray(flow_accumulation, dtype=np.float64), 1.0)
    a = fa * cell_area_m2 / cell_width_m
    tan_beta = np.tan(np.deg2rad(np.asarray(slope_deg, dtype=np.float64))) + epsilon
    return np.log(a * tan_beta)


def height_above_nearest_drainage(
    z: np.ndarray,
    receiver: np.ndarray,
    flow_accumulation: np.ndarray,
    *,
    drainage_threshold_cells: float,
    valid: np.ndarray | None = None,
) -> np.ndarray:
    """HAND: elevation above the channel each cell drains into, in metres.

    Follows the D8 receiver chain downstream until it reaches a cell whose flow
    accumulation exceeds ``drainage_threshold_cells`` - the modelled channel
    network - and returns the elevation difference to it.

    HAND is the strongest purely-topographic flood predictor there is, and it
    is strong precisely because it is *not* a function of elevation or slope. A
    cell 2 m above its channel floods whether it sits at 10 m or 300 m above
    sea level, and absolute elevation cannot distinguish the two. This is the
    clearest case on the list of terrain variance that the existing elevation
    and slope terms structurally cannot carry.

    Resolved by pointer doubling: ``target = target[target]`` repeated until no
    target moves. Channel cells point at themselves, so the chain converges to
    the first channel downstream in ``ceil(log2(path length))`` passes rather
    than one pass per step.
    """
    arr = np.asarray(z, dtype=np.float64)
    recv = np.asarray(receiver, dtype=np.int64).ravel()
    fa = np.asarray(flow_accumulation, dtype=np.float64).ravel()
    n = recv.size
    mask = (
        np.ones(n, dtype=bool)
        if valid is None
        else np.asarray(valid, dtype=bool).ravel()
    )
    is_channel = (fa >= drainage_threshold_cells) & mask
    # A self-receiving outlet is the end of the line: treat it as drainage so
    # cells draining to it get a finite HAND instead of never terminating.
    is_channel |= (recv == np.arange(n)) & mask

    target = np.where(is_channel, np.arange(n), recv)
    for _ in range(64):
        nxt = target[target]
        if np.array_equal(nxt, target):
            break
        target = nxt
    else:  # pragma: no cover - 2**64 cells cannot exist
        raise RuntimeError("HAND pointer doubling failed to converge")

    hand = arr.ravel() - arr.ravel()[target]
    out = np.where(mask, np.maximum(hand, 0.0), np.nan)
    return out.reshape(arr.shape)
