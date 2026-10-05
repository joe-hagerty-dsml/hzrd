"""Tests for the 3DEP elevation source and the per-cell terrain layer.

All offline: the network fetch is exercised through its file cache, and the
geometry is checked against synthetic rasters whose answers are known
analytically.

The layer exists to replace mock terrain in ``orchestration.state_runner``,
where slope is the most consequential invention - it drives flood routing and
the topographic wetness index, soil saturation, frost-heave drainage and the
shrink-swell term in drought. Measured on Rhode Island, real per-cell slope at
res 8 averages 1.92 degrees against a mock linspace of 0.5 to 20.
"""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from hazard_platform.sources import elevation as el


def _window(values: list[list[float]], *, box=(-71.5, 41.5, -71.4, 41.6)):
    return el.RasterWindow(np.array(values, dtype=np.float64), *box)


def _tiff_bytes(values: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(values.astype(np.float32), mode="F").save(buf, format="TIFF")
    return buf.getvalue()


@pytest.mark.unit
class TestRasterWindow:
    def test_pixel_size_is_latitude_corrected(self) -> None:
        """A degree of longitude is much shorter than a degree of latitude here.

        ~83 km against ~111 km at 41.5 N. Treating pixels as square would bias
        every slope toward the east-west direction.
        """
        w = _window([[0.0, 0.0], [0.0, 0.0]])
        dx, dy = w.pixel_size_m()
        assert dx < dy
        assert dx == pytest.approx(0.05 * 111320 * math.cos(math.radians(41.55)), rel=1e-3)

    def test_pixel_centres_run_north_to_south(self) -> None:
        """Raster row 0 is the NORTH edge, as GeoTIFF convention requires."""
        w = _window([[1.0, 2.0], [3.0, 4.0]])
        lat, lon = w.pixel_centres()
        assert lat[0] > lat[-1]
        assert lon[0] < lon[-1]
        assert lat[0] == pytest.approx(41.575)
        assert lon[0] == pytest.approx(-71.475)


@pytest.mark.unit
class TestSlope:
    def test_a_flat_raster_has_zero_slope(self) -> None:
        w = _window([[50.0] * 4 for _ in range(4)])
        s = el.slope_degrees(w, land=np.ones(w.shape, dtype=bool))
        assert np.nanmax(s) == pytest.approx(0.0)

    def test_slope_uses_metre_spacing_on_BOTH_axes(self) -> None:
        """An east-west ramp is steeper than a north-south ramp of equal rise.

        Same rise per pixel, but the east-west pixel is ~83 m against ~111 m,
        so the gradient - and the slope - must be larger. This is the assertion
        that fails if the spacing is ever treated as square.
        """
        rise = np.tile(np.arange(4.0), (4, 1))          # increases with column
        ew = el.slope_degrees(_window(rise.tolist()), land=np.ones((4, 4), bool))
        ns = el.slope_degrees(_window(rise.T.tolist()), land=np.ones((4, 4), bool))
        assert np.nanmean(ew) > np.nanmean(ns)

    def test_a_known_gradient_gives_the_expected_angle(self) -> None:
        w = _window([[0.0, 0.0], [0.0, 0.0]])
        dx, _dy = w.pixel_size_m()
        # One metre of rise per pixel eastward.
        ramp = _window([[0.0, 1.0], [0.0, 1.0]])
        s = el.slope_degrees(ramp, land=np.ones((2, 2), bool))
        assert np.nanmean(s) == pytest.approx(math.degrees(math.atan(1.0 / dx)), rel=0.02)

    def test_water_is_excluded_rather_than_treated_as_a_cliff(self) -> None:
        """3DEP returns a negative sentinel over water.

        Differencing land against it would manufacture a cliff at every
        shoreline, so water is masked before the gradient and after it.
        """
        values = [[10.0, 10.0], [-32.0, -32.0]]
        w = _window(values)
        land = w.values > el.SEA_LEVEL_FLOOR_M
        s = el.slope_degrees(w, land=land)
        assert np.isnan(s[1]).all()
        assert np.nanmax(s) < 1.0, "a shoreline should not read as a cliff"

    def test_the_shore_fixture_must_not_sit_at_its_own_mean(self) -> None:
        """The fixture above cannot detect the defect it describes.

        Its land is a uniform 10 m, so the mean-elevation fill the reader used
        to apply was also 10 m and no step existed to difference. A constant
        fill is a cliff only where the constant differs from the local ground
        - which is everywhere on a real coast and nowhere on flat test data.
        Here the land ramps, so a constant fill really would stand a wall in
        the sea.
        """
        ramp = np.tile(np.linspace(0.0, 60.0, 40), (40, 1))
        ramp[:, 25:] = -32.0
        w = _window(ramp.tolist(), box=(-71.5, 41.5, -71.4935, 41.5065))
        land = w.values > el.SEA_LEVEL_FLOOR_M
        s = el.slope_degrees(w, land=land)
        shore = s[:, 24]
        interior = s[:, 5:20]
        assert np.nanmax(shore) < 2.0 * np.nanmax(interior), (
            "the shoreline column reads much steeper than the uniform ramp "
            "behind it, so water is still being differenced as land"
        )


@pytest.mark.unit
class TestCellTerrain:
    def test_every_land_pixel_is_counted_exactly_once(self) -> None:
        values = np.full((12, 12), 30.0)
        values[0, :] = -32.0            # a strip of water
        df = el.cell_terrain(_window(values.tolist()), resolution=9)
        assert df["land_pixels"].sum() == int((values > el.SEA_LEVEL_FLOOR_M).sum())

    def test_exact_zero_is_masked_as_ocean(self) -> None:
        """The defect this module shipped with, now a guard.

        3DEP returns **exactly 0.0** over open ocean rather than a negative
        sentinel. The first version masked only elevations below -1 m, so on the
        Rhode Island bbox it admitted 32.5 % of pixels - the Atlantic - as land
        at zero slope, and reported a mean slope of 1.39 degrees where the land
        figure is 1.92. The earlier tests all passed, because none of them fed
        in a zero-valued sea.
        """
        values = np.array([
            [40.0, 40.0, 0.0, 0.0],
            [42.0, 41.0, 0.0, 0.0],
        ])
        w = _window(values.tolist())
        mask = el.land_mask(w)
        assert mask[:, :2].all(), "real land was masked out"
        assert not mask[:, 2:].any(), "exact-zero ocean was admitted as land"
        df = el.cell_terrain(w, resolution=9)
        assert df["land_pixels"].sum() == 4

    def test_cell_terrain_uses_the_same_mask_as_land_mask(self) -> None:
        """One definition of land, not two that can drift apart."""
        values = np.array([[30.0, 0.0], [-32.0, 31.0]])
        w = _window(values.tolist())
        assert el.cell_terrain(w, resolution=9)["land_pixels"].sum() == int(
            el.land_mask(w).sum(),
        )

    def test_the_exact_zero_rule_can_be_turned_off(self) -> None:
        """A domain whose DEM legitimately reports 0.0 land needs the escape."""
        w = _window([[0.0, 5.0], [0.0, 6.0]])
        assert el.land_mask(w).sum() == 2
        assert el.land_mask(w, mask_exact_zero=False).sum() == 4

    def test_water_only_rasters_return_empty(self) -> None:
        assert el.cell_terrain(
            _window([[-32.0, -32.0], [-32.0, -32.0]]), resolution=9,
        ).empty

    def test_local_relief_is_the_within_cell_range(self) -> None:
        """Two cells can share a mean elevation and differ entirely in relief.

        The bbox here is deliberately tiny - ~200 m, inside a single res-8 cell
        - because relief is a WITHIN-cell statistic. A first version of this
        test used a 0.1 degree box at res 7, which spans about twenty cells, so
        no cell contained both halves of the step and every cell correctly
        reported zero relief. The test was wrong, not the code.
        """
        box = (-71.5, 41.5, -71.4975, 41.5025)
        flat = el.cell_terrain(
            _window([[50.0] * 8 for _ in range(8)], box=box), resolution=8,
        )
        assert len(flat) == 1, "the fixture must fall inside one cell"
        assert flat["elevation_range_m"].max() == pytest.approx(0.0)

        stepped = np.full((8, 8), 50.0)
        stepped[:4] = 10.0
        stepped[4:] = 90.0             # same mean, 80 m of relief
        rough = el.cell_terrain(_window(stepped.tolist(), box=box), resolution=8)
        assert len(rough) == 1
        assert rough["elevation_m"].iloc[0] == pytest.approx(50.0)
        assert rough["elevation_range_m"].iloc[0] == pytest.approx(80.0)

    @pytest.mark.parametrize("res", [-1, 16])
    def test_resolution_is_validated(self, res) -> None:
        with pytest.raises(ValueError, match="resolution"):
            el.cell_terrain(_window([[1.0]]), resolution=res)


@pytest.mark.unit
class TestTheLandMaskIsBoundedBothWays:
    """3DEP returns three distinct kinds of not-ground, found in this order.

    The floor and the exact-zero rule came first (the Atlantic reading as flat
    land). The ceiling and the despeckle came later, from Nantucket, and both
    were invisible until a county TPI came out at 2.9e16.
    """

    def test_uninitialised_float32_garbage_is_not_land(self) -> None:
        """``values > -1.0`` admits 5.24e36, which is what the raster holds."""
        w = _window([[10.0, 5.24e36], [20.0, -1.43e19]])
        mask = el.land_mask(w)
        assert mask.tolist() == [[True, False], [True, False]]

    def test_nan_and_infinity_are_not_land(self) -> None:
        """Neither compares true against either bound, which is the point of
        writing the test as a range rather than as a floor plus a sentinel."""
        w = _window([[10.0, np.nan], [np.inf, -np.inf]])
        assert el.land_mask(w).tolist() == [[True, False], [False, False]]

    def test_everest_would_still_be_land(self) -> None:
        """The ceiling has to be unreachable by real ground, not merely high.

        Tested with the despeckle off, because a 2x2 patch holding 8 849 m
        beside 0.5 m genuinely IS a spike - the two guards answer different
        questions and mixing them in one fixture tests neither.
        """
        w = _window([[8849.0, 4421.0], [100.0, 0.5]])
        assert el.land_mask(w, despeckle=False).all()

    def test_a_smooth_high_altitude_surface_survives_both_guards(self) -> None:
        """Park County MT: 3 389 m, and the despeckle removes 1 pixel in 1.66
        million without lowering the maximum at all."""
        high = np.full((30, 30), 4000.0) + np.tile(np.arange(30) * 2.0, (30, 1))
        mask = el.land_mask(el.RasterWindow(high, -110.6, 45.4, -110.5, 45.5))
        assert mask.all()

    def test_an_isolated_spike_is_removed_but_a_real_mountain_is_not(self) -> None:
        """The distinction the median makes.

        On a uniformly steep surface the 5x5 median sits near the centre pixel,
        so the deviation is small however steep the ground. Only an isolated
        spire deviates - and on 3DEP's Nantucket raster every bad region is
        exactly one pixel across.
        """
        ramp = np.tile(np.linspace(0.0, 2000.0, 40), (40, 1))
        land_before = el.land_mask(el.RasterWindow(ramp.copy(), -71.5, 41.5, -71.4, 41.6))
        spiked = ramp.copy()
        spiked[20, 20] = 3000.0
        after = el.land_mask(el.RasterWindow(spiked, -71.5, 41.5, -71.4, 41.6))
        assert not after[20, 20], "the spike survived"
        # ...and nothing else moved: a 2000 m ramp is real terrain.
        removed = land_before & ~after
        assert removed.sum() == 1

    def test_the_despeckle_does_not_eat_the_coastline(self) -> None:
        """Water is filled to the nearest land value before the median.

        Compared against a -32 m sentinel instead, every shoreline pixel would
        deviate by tens of metres and the guard would remove the coast.
        """
        values = np.full((30, 30), 60.0)
        values[:, 20:] = -32.0
        mask = el.land_mask(el.RasterWindow(values, -71.5, 41.5, -71.4, 41.6))
        assert mask[:, :20].all(), "shoreline pixels were despeckled away"
        assert not mask[:, 20:].any()

    def test_despeckling_can_be_turned_off(self) -> None:
        """So the effect of the guard is measurable rather than assumed."""
        spiked = np.full((20, 20), 10.0)
        spiked[10, 10] = 900.0
        w = el.RasterWindow(spiked, -71.5, 41.5, -71.4, 41.6)
        assert el.land_mask(w, despeckle=False)[10, 10]
        assert not el.land_mask(w, despeckle=True)[10, 10]

    def test_an_all_water_window_does_not_fail_the_despeckle(self) -> None:
        w = _window([[0.0, 0.0], [-32.0, -32.0]])
        assert not el.land_mask(w).any()


@pytest.mark.unit
class TestFetch:
    def test_the_cache_is_read_without_touching_the_network(self, tmp_path) -> None:
        cache = tmp_path / "dem.tif"
        cache.write_bytes(_tiff_bytes(np.full((4, 4), 25.0)))
        w = el.fetch_elevation_raster(
            -71.5, 41.5, -71.4, 41.6, size=(4, 4), cache_path=cache,
            url="https://invalid.invalid/never-called",
        )
        assert w.shape == (4, 4)
        assert w.values.mean() == pytest.approx(25.0)

    def test_an_oversize_request_is_refused_before_the_network(self) -> None:
        """The ImageServer caps at 8000 px; say so rather than get a 400."""
        with pytest.raises(ValueError, match="exceeds the ImageServer cap"):
            el.fetch_elevation_raster(
                -72.0, 41.0, -71.0, 42.0, size=(9000, 100),
                url="https://invalid.invalid/never-called",
            )

    def test_a_non_tiff_response_is_raised_not_parsed(self, tmp_path, monkeypatch) -> None:
        """An ArcGIS error comes back as JSON with HTTP 200."""
        class _Resp:
            def __enter__(self): return self
            def __exit__(self, *exc): return None
            def read(self): return b'{"error":{"code":400}}'

        monkeypatch.setattr(el.urllib.request, "urlopen", lambda *a, **k: _Resp())
        with pytest.raises(RuntimeError, match="3DEP failed") as caught:
            el.fetch_elevation_raster(
                -71.5, 41.5, -71.4, 41.6, size=(4, 4), attempts=1,
            )
        assert "did not return a TIFF" in str(caught.value.__cause__)

    def test_a_transient_failure_is_retried_and_then_succeeds(self, monkeypatch) -> None:
        """A tiled read multiplies the exposure: one 500 on tile 24 of 25 must
        not lose the whole run."""
        payload = _tiff_bytes(np.full((4, 4), 7.0))
        calls = {"n": 0}

        class _Resp:
            def __enter__(self): return self
            def __exit__(self, *exc): return None
            def read(self):
                calls["n"] += 1
                if calls["n"] < 3:
                    raise OSError("transient")
                return payload

        monkeypatch.setattr(el.urllib.request, "urlopen", lambda *a, **k: _Resp())
        w = el.fetch_elevation_raster(
            -71.5, 41.5, -71.4, 41.6, size=(4, 4), backoff_s=0.0,
        )
        assert calls["n"] == 3
        assert w.values.mean() == pytest.approx(7.0)


@pytest.mark.unit
class TestAgainstTheRealRhodeIslandDEM:
    CACHE = Path("examples/demo_outputs/cache/dep_elevation_ri.tif")

    @pytest.fixture
    def window(self):
        if not self.CACHE.exists():
            pytest.skip("3DEP extract not cached")
        return el.fetch_elevation_raster(
            -71.95, 41.05, -71.05, 42.05, cache_path=self.CACHE,
        )

    def test_elevations_are_physically_plausible_for_new_england(self, window) -> None:
        land = window.values > el.SEA_LEVEL_FLOOR_M
        assert 0.0 < float(np.nanmax(window.values[land])) < 400.0

    def test_rhode_island_is_flat_which_the_mock_did_not_believe(self, window) -> None:
        """The finding that motivates this module.

        The mock slope is a linspace from 0.5 to 20 degrees; the real mean at
        res 8 is under 3. If a future domain genuinely is steep this assertion
        should be scoped to Rhode Island rather than deleted.
        """
        df = el.cell_terrain(window, resolution=8)
        assert len(df) > 3000
        # Over LAND only: 1.92 deg mean, 1.81 median, 4.17 p95 at the time of
        # writing. Including the zero-valued Atlantic gave 1.39, which
        # flattered it; filling the Atlantic with the mean land elevation gave
        # 2.65, which flattered it the other way by differencing a fictitious
        # 30 m wall into every coastal pixel.
        assert df["slope_deg"].mean() < 4.0
        assert df["slope_deg"].quantile(0.95) < 12.0

    def test_the_atlantic_is_not_counted_as_land(self, window) -> None:
        """A third of this bbox is ocean, so the land fraction must show it."""
        fraction = float(el.land_mask(window).mean())
        assert 0.5 < fraction < 0.8, (
            f"{fraction:.0%} of the bbox read as land; the Atlantic is roughly "
            f"a third of it"
        )
