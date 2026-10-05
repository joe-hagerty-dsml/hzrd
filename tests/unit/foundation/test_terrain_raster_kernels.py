"""Tests for the 2-D terrain derivative kernels.

Every surface here has an answer known analytically, because the failure mode
these kernels invite is not a crash but a plausible wrong number: a sign flip
puts the wet cells on the ridges, a transposed axis sends every aspect 90
degrees around, and nothing downstream complains.

The sign conventions in particular are asserted rather than documented, since
they differ between GRASS, ArcGIS and the literature and the docstring is not
enforceable.
"""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.terrain import raster_kernels as rk

DX, DY = 10.0, 10.0
N = 41


def _grid(n: int = N) -> tuple[np.ndarray, np.ndarray]:
    """``(x_east, y_north)`` in metres about the centre, for a north-up raster."""
    jj, ii = np.meshgrid(np.arange(n), np.arange(n))
    return (jj - n // 2) * DX, (n // 2 - ii) * DY


#: Interior slice, away from the replicated edge ring.
CORE = (slice(3, -3), slice(3, -3))


@pytest.mark.unit
class TestGradientsAndSlope:
    def test_slope_of_a_known_plane_is_exact(self) -> None:
        x, _ = _grid()
        z = 0.1 * x
        d = rk.surface_derivatives(z, DX, DY)
        assert d.slope_deg[CORE] == pytest.approx(np.degrees(np.arctan(0.1)), abs=1e-9)

    def test_unequal_pixel_spacing_is_honoured(self) -> None:
        """A degree of longitude is shorter than a degree of latitude.

        Treating pixels as square biases every gradient toward east-west, so
        the same array read at 7.5 m east and 10 m north must give a different
        slope than at 10 x 10.
        """
        _, y = _grid()
        z = 0.1 * y
        square = rk.surface_derivatives(z, 10.0, 10.0).slope_deg[CORE].mean()
        tall = rk.surface_derivatives(z, 7.5, 10.0).slope_deg[CORE].mean()
        # The gradient is purely north-south, so only dy matters: identical.
        assert square == pytest.approx(tall, abs=1e-12)
        z_east = 0.1 * _grid()[0]
        wide = rk.surface_derivatives(z_east, 7.5, 10.0).slope_deg[CORE].mean()
        assert wide > square  # same rise, shorter run

    def test_aspect_points_downhill_clockwise_from_north(self) -> None:
        x, y = _grid()
        cases = {
            "rises to the east, so water runs west": (0.1 * x, 270.0),
            "rises to the west, so water runs east": (-0.1 * x, 90.0),
            "rises to the north, so water runs south": (0.1 * y, 180.0),
            "rises to the south, so water runs north": (-0.1 * y, 0.0),
        }
        for label, (z, expected) in cases.items():
            got = rk.surface_derivatives(z, DX, DY).aspect_deg[CORE]
            assert got == pytest.approx(expected, abs=1e-6), label

    def test_flat_ground_has_no_aspect(self) -> None:
        """NaN, not zero.

        ``arctan2(0, 0)`` is 0, which would pile every flat pixel - water,
        fill, paved lots, and on a centimetre-quantised DEM a great many
        others - onto due north and drag the circular mean with them.
        """
        z = np.full((9, 9), 12.5)
        d = rk.surface_derivatives(z, DX, DY)
        assert np.isnan(d.aspect_deg).all()
        # ...but northness and eastness must be 0, NOT NaN. They are summed per
        # H3 cell downstream, where one NaN pixel would void the whole cell.
        assert not np.isnan(d.northness).any()
        assert d.northness == pytest.approx(0.0)
        assert d.eastness == pytest.approx(0.0)

    def test_one_flat_pixel_does_not_void_a_cell_of_northness(self) -> None:
        x, _ = _grid(11)
        z = 0.2 * x
        # Horn's method reads six neighbours, so one altered pixel is not a
        # flat pixel: the patch has to be big enough to flatten the 3x3 window.
        z[4:7, 4:7] = z[5, 5]
        d = rk.surface_derivatives(z, DX, DY)
        assert np.isnan(d.aspect_deg).any()
        assert np.isfinite(d.northness).all()
        assert np.isfinite(np.nansum(d.eastness))

    def test_northness_and_eastness_are_the_cartesian_aspect(self) -> None:
        x, _ = _grid()
        z = -0.1 * x  # rises west, faces east
        d = rk.surface_derivatives(z, DX, DY)
        assert d.eastness[CORE] == pytest.approx(np.sin(np.arctan(0.1)), abs=1e-9)
        assert d.northness[CORE] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.unit
class TestCurvatureSigns:
    """The sign convention, asserted. See the module docstring."""

    def test_converging_hollow_is_positive_plan_curvature(self) -> None:
        x, y = _grid()
        valley = 0.05 * y + 0.0004 * x**2   # cross-section rises away from axis
        ridge = 0.05 * y - 0.0004 * x**2    # cross-section falls away from axis
        axis = (N // 2, N // 2)
        assert rk.surface_derivatives(valley, DX, DY).plan_curvature[axis] > 0
        assert rk.surface_derivatives(ridge, DX, DY).plan_curvature[axis] < 0

    def test_accelerating_convex_slope_is_positive_profile_curvature(self) -> None:
        x, _ = _grid()
        convex = -0.002 * x**2   # grade steepens downslope
        concave = 0.002 * x**2   # grade eases, flow decelerates and deposits
        off_axis = (N // 2, N // 2 + 10)
        assert rk.surface_derivatives(convex, DX, DY).profile_curvature[off_axis] > 0
        assert rk.surface_derivatives(concave, DX, DY).profile_curvature[off_axis] < 0

    def test_a_plane_has_no_curvature(self) -> None:
        x, y = _grid()
        d = rk.surface_derivatives(0.1 * x + 0.05 * y, DX, DY)
        assert np.abs(d.profile_curvature[CORE]).max() < 1e-12
        assert np.abs(d.plan_curvature[CORE]).max() < 1e-12
        assert np.abs(d.total_curvature[CORE]).max() < 1e-12


@pytest.mark.unit
class TestRuggedness:
    def test_vrm_is_zero_on_any_tilted_plane(self) -> None:
        """The property that makes VRM worth having next to slope."""
        x, y = _grid()
        for grade in (0.0, 0.1, 0.5, 1.0):
            z = grade * x + 0.3 * grade * y
            d = rk.surface_derivatives(z, DX, DY)
            vrm = rk.vector_ruggedness_measure(d.slope_deg, d.aspect_deg)
            assert vrm[CORE].max() < 1e-12, f"grade {grade}"

    def test_tri_is_not_zero_on_a_tilted_plane(self) -> None:
        """TRI confounds roughness with steepness; the pair is the point."""
        x, _ = _grid()
        d = rk.surface_derivatives(0.3 * x, DX, DY)
        assert rk.terrain_ruggedness_index(0.3 * x)[CORE].mean() > 5.0
        assert rk.vector_ruggedness_measure(d.slope_deg, d.aspect_deg)[CORE].max() < 1e-12

    def test_noise_raises_vrm_and_residual_roughness(self) -> None:
        x, _ = _grid()
        smooth = 0.1 * x
        rough = smooth + np.random.default_rng(0).normal(0.0, 0.5, smooth.shape)
        ds = rk.surface_derivatives(smooth, DX, DY)
        dr = rk.surface_derivatives(rough, DX, DY)
        assert (
            rk.vector_ruggedness_measure(dr.slope_deg, dr.aspect_deg)[CORE].mean()
            > rk.vector_ruggedness_measure(ds.slope_deg, ds.aspect_deg)[CORE].mean()
        )
        assert (
            rk.residual_roughness(rough, radius_m=20.0, dx=DX, dy=DY)[CORE].mean()
            > 10 * rk.residual_roughness(smooth, radius_m=20.0, dx=DX, dy=DY)[CORE].mean()
        )

    def test_residual_roughness_ignores_a_steady_grade(self) -> None:
        """A smooth 30-degree hillside is not rough, however large its elevation std."""
        x, _ = _grid()
        z = 0.577 * x  # ~30 degrees
        rough = rk.residual_roughness(z, radius_m=30.0, dx=DX, dy=DY)
        # Interior only: this kernel is two stacked box filters, so edge
        # replication contaminates a 2 * radius border - which is exactly why
        # SurfaceScales.halo_px doubles the radius for it.
        deep = (slice(8, -8), slice(8, -8))
        assert rough[deep].max() < 1e-6   # two stacked filters, so round-off
        assert z[deep].std() > 40.0
        assert rough[0, 0] > 1.0  # and the border really is contaminated


@pytest.mark.unit
class TestNeighbourhoodShape:
    def test_tpi_is_positive_on_a_ridge_and_negative_in_a_trough(self) -> None:
        x, _ = _grid(61)
        z = 20.0 * np.cos(2 * np.pi * x / 400.0)
        tpi = rk.topographic_position_index(z, radius_m=80.0, dx=DX, dy=DY)
        assert tpi[30, 30] > 0      # crest of the cosine
        assert tpi[30, 10] < 0      # trough

    def test_tpi_is_zero_on_a_uniform_slope_at_any_steepness(self) -> None:
        """TPI measures position, not tilt - that is what separates it from slope."""
        x, _ = _grid(61)
        for grade in (0.05, 0.3, 1.0):
            tpi = rk.topographic_position_index(grade * x, radius_m=80.0, dx=DX, dy=DY)
            assert np.abs(tpi[10:-10, 10:-10]).max() < 1e-9, f"grade {grade}"

    def test_the_neighbourhood_is_circular_in_metres_not_in_pixels(self) -> None:
        """On 7.5 x 10 m pixels a pixel-space disk is an ellipse on the ground.

        A single spike is a clean probe: the set of pixels whose TPI it
        disturbs is exactly the kernel's footprint, so the footprint's extent
        in each direction can be read off directly.
        """
        z = np.zeros((81, 81))
        z[40, 40] = 100.0
        tpi = rk.topographic_position_index(z, radius_m=150.0, dx=7.5, dy=15.0)
        touched = np.abs(tpi) > 1e-9
        half_cols = int(touched[40].sum() // 2)
        half_rows = int(touched[:, 40].sum() // 2)
        # 150 m is 20 columns but only 10 rows.
        assert half_cols == pytest.approx(20, abs=1)
        assert half_rows == pytest.approx(10, abs=1)

    def test_roughness_rejects_a_window_under_three_pixels(self) -> None:
        with pytest.raises(ValueError, match="at least 3 px"):
            rk.residual_roughness(np.zeros((9, 9)), radius_m=1.0, dx=10.0, dy=10.0)


@pytest.mark.unit
class TestSolarAndShelter:
    def test_folded_aspect_is_coldest_at_northeast(self) -> None:
        folded = rk.folded_aspect_degrees(np.array([45.0, 225.0, 135.0, 315.0]))
        assert folded[0] == pytest.approx(0.0)    # NE
        assert folded[1] == pytest.approx(180.0)  # SW
        assert folded[2] == pytest.approx(90.0)
        assert folded[3] == pytest.approx(90.0)

    def test_heat_load_ranks_southwest_above_northeast(self) -> None:
        slope = np.full(4, 20.0)
        aspect = np.array([45.0, 135.0, 225.0, 315.0])
        hli = rk.heat_load_index(slope, aspect, 41.5)
        assert hli[2] > hli[1] > hli[0]   # SW > SE > NE
        assert hli[2] > hli[3]            # SW > NW

    def test_flat_ground_gets_the_neutral_heat_load(self) -> None:
        """A horizontal surface has no azimuth; the aspect terms must not swing it."""
        hli_flat = rk.heat_load_index(np.array([0.0]), np.array([np.nan]), 41.5)
        assert np.isfinite(hli_flat).all()
        assert hli_flat[0] == pytest.approx(
            rk.heat_load_index(np.array([0.0]), np.array([135.0]), 41.5)[0],
        )

    def test_horizon_angle_sees_an_upwind_wall(self) -> None:
        z = np.zeros((41, 41))
        z[:, :10] = 100.0  # a wall to the WEST
        west = rk.horizon_angle(
            z, dx=DX, dy=DY, azimuth_deg=270.0, max_distance_m=300.0, n_steps=30,
        )
        east = rk.horizon_angle(
            z, dx=DX, dy=DY, azimuth_deg=90.0, max_distance_m=300.0, n_steps=30,
        )
        assert west[20, 20] > 20.0
        assert east[20, 20] <= 0.0

    def test_sx_is_negative_on_an_exposed_summit(self) -> None:
        """Clipping shelter at zero would make a hilltop look like a plain."""
        x, y = _grid(61)
        hill = 200.0 * np.exp(-(x**2 + y**2) / (2 * 150.0**2))
        sx = rk.topographic_shelter_sx(
            hill, dx=DX, dy=DY, wind_direction_deg=270.0,
            max_distance_m=400.0, n_steps=20,
        )
        assert sx[30, 30] < 0.0            # summit: everything upwind is lower
        assert sx[30, 45] > 0.0            # lee flank: the hill is upwind

    def test_sky_view_factor_is_one_on_a_plain_and_low_in_a_pit(self) -> None:
        plain = np.zeros((61, 61))
        svf_plain = rk.sky_view_factor(
            plain, dx=DX, dy=DY, max_distance_m=300.0, n_steps=20,
        )
        assert svf_plain[30, 30] == pytest.approx(1.0)
        pit = np.full((61, 61), 100.0)
        pit[28:33, 28:33] = 0.0
        svf_pit = rk.sky_view_factor(
            pit, dx=DX, dy=DY, max_distance_m=300.0, n_steps=20,
        )
        assert svf_pit[30, 30] < 0.5


@pytest.mark.unit
class TestFlowRouting:
    @staticmethod
    def _valley(n: int = 61) -> np.ndarray:
        """A V-shaped valley draining south, steeper across than along.

        The cross-valley grade has to EXCEED the down-valley grade or D8 never
        turns toward the axis: each column drains straight south on its own,
        flow never concentrates, and HAND comes out identical on every flank
        because every column reaches its channel after the same descent. A
        fixture that looks like a valley is not necessarily one.
        """
        x, y = _grid(n)
        return 0.02 * y + 0.08 * np.abs(x) + 100.0

    def test_flow_accumulation_conserves_every_cell(self) -> None:
        z = self._valley()
        recv = rk.d8_receivers(z, dx=DX, dy=DY)
        fa = rk.d8_flow_accumulation(recv)
        assert fa.min() >= 1.0
        # Everything must arrive at the outlets, and nowhere else.
        outlets = recv == np.arange(z.size).reshape(z.shape)
        assert fa[outlets].sum() == pytest.approx(float(z.size))

    def test_an_unfilled_pit_swallows_flow_and_filling_recovers_it(self) -> None:
        z = self._valley()
        pitted = z.copy()
        pitted[30, 30] -= 20.0
        raw = rk.d8_flow_accumulation(rk.d8_receivers(pitted, dx=DX, dy=DY))
        filled = rk.fill_depressions(pitted)
        fixed = rk.d8_flow_accumulation(rk.d8_receivers(filled, dx=DX, dy=DY))
        assert raw.max() < z.size          # flow lost into the pit
        assert fixed.max() == z.size       # and recovered
        assert (filled >= pitted - 1e-12).all()
        assert int((filled > pitted + 1e-9).sum()) == 1

    def test_filling_only_raises_ground(self) -> None:
        rng = np.random.default_rng(3)
        z = rng.normal(50.0, 5.0, (40, 40))
        filled = rk.fill_depressions(z)
        assert (filled >= z - 1e-12).all()

    def test_water_is_an_outlet_not_a_wall(self) -> None:
        """Walling off the sea would fill every coastal basin to its inland saddle."""
        x, _ = _grid(40)
        z = 60.0 - 0.05 * x          # a coastal plain descending to the east
        z[20, 20] -= 15.0            # with a pit in it
        sea = np.ones(z.shape, dtype=bool)
        sea[:, 32:] = False          # and the Atlantic on the east side
        z[:, 32:] = 0.0
        as_outlet = rk.fill_depressions(z, valid=sea)
        as_wall = rk.fill_depressions(np.where(sea, z, 1e4))
        # Treated as an outlet, only the pit fills.
        assert int((as_outlet > z + 0.01).sum()) == 1
        # Walled off, the plain has nowhere to drain and floods wholesale.
        assert int((as_wall > z + 0.01).sum()) > 100

    def test_receivers_rank_by_gradient_not_by_raw_drop(self) -> None:
        """On 7.5 x 10 m pixels the northern neighbour is further away.

        Ranking by drop alone would send flow north-south far too often.
        """
        z = np.array([
            [100.0, 94.0, 100.0],
            [100.0, 100.0, 95.0],
            [100.0, 100.0, 100.0],
        ])
        # North drops 6 m over 10 m; east drops 5 m over 7.5 m - steeper.
        recv = rk.d8_receivers(z, dx=7.5, dy=10.0)
        assert recv[1, 1] == 1 * 3 + 2      # the eastern cell
        recv_square = rk.d8_receivers(z, dx=10.0, dy=10.0)
        assert recv_square[1, 1] == 0 * 3 + 1   # the northern cell

    def test_a_cyclic_receiver_graph_is_reported_not_silently_truncated(self) -> None:
        recv = np.array([[1, 0]])   # two cells pointing at each other
        with pytest.raises(RuntimeError, match="cycle"):
            rk.d8_flow_accumulation(recv)

    def test_twi_is_higher_in_the_valley_axis(self) -> None:
        z = rk.fill_depressions(self._valley())
        recv = rk.d8_receivers(z, dx=DX, dy=DY)
        fa = rk.d8_flow_accumulation(recv)
        slope = rk.slope_degrees(*rk.horn_gradients(z, DX, DY))
        twi = rk.topographic_wetness_index(
            fa, slope, cell_area_m2=DX * DY, cell_width_m=DX,
        )
        assert twi[30, 30] > twi[30, 40]

    def test_wetness_and_stream_power_respond_oppositely_to_slope(self) -> None:
        """TWI divides by the grade where SPI multiplies by it.

        Asserted on the kernels directly rather than on a synthetic valley: in
        a V whose axis is also its flattest line, the two effects very nearly
        cancel in SPI and the geometry decides the sign, not the physics.
        """
        fa = np.array([100.0, 100.0])
        slope = np.array([1.0, 10.0])
        kw = {"cell_area_m2": 100.0, "cell_width_m": 10.0}
        twi = rk.topographic_wetness_index(fa, slope, **kw)
        spi = rk.stream_power_index(fa, slope, **kw)
        assert twi[0] > twi[1]      # flatter ground is wetter
        assert spi[1] > spi[0]      # steeper ground has more erosive power
        # ...and both grow with contributing area at fixed slope.
        big = np.array([100.0, 10_000.0])
        flat = np.array([5.0, 5.0])
        assert rk.topographic_wetness_index(big, flat, **kw)[1] > \
            rk.topographic_wetness_index(big, flat, **kw)[0]
        assert rk.stream_power_index(big, flat, **kw)[1] > \
            rk.stream_power_index(big, flat, **kw)[0]

    def test_hand_is_zero_in_the_channel_and_rises_up_the_flank(self) -> None:
        z = rk.fill_depressions(self._valley())
        recv = rk.d8_receivers(z, dx=DX, dy=DY)
        fa = rk.d8_flow_accumulation(recv)
        hand = rk.height_above_nearest_drainage(
            z, recv, fa, drainage_threshold_cells=50.0,
        )
        # Zero everywhere the routing says there is a channel, by definition.
        assert hand[fa >= 50.0] == pytest.approx(0.0, abs=1e-9)
        assert hand[30, 45] > hand[30, 35] > 0.0
        assert np.nanmin(hand) >= 0.0

    def test_hand_separates_cells_that_elevation_cannot(self) -> None:
        """Two terraces at very different elevations, both 2 m above their channel.

        This is the whole case for HAND: absolute elevation says these cells
        are nothing alike, and for flooding they are identical.
        """
        z = np.zeros((9, 60))
        for j in range(60):
            z[:, j] = 300.0 - 5.0 * j   # a long descending channel
        z[0, :] += 2.0                   # a terrace 2 m above it, everywhere
        z[8, :] += 2.0
        recv = rk.d8_receivers(z, dx=DX, dy=DY)
        fa = rk.d8_flow_accumulation(recv)
        hand = rk.height_above_nearest_drainage(
            z, recv, fa, drainage_threshold_cells=5.0,
        )
        high, low = hand[0, 5], hand[0, 50]
        assert z[0, 5] - z[0, 50] == pytest.approx(225.0)   # 225 m apart in elevation
        assert high == pytest.approx(low, abs=0.5)          # and the same HAND
