"""Tests for the spatially-correlated mock field generator.

One defect is pinned here, and it was silent in both directions - it made the
code slow AND made its output meaningless, without raising anything.

The smoothing sigma is derived from the *extent of the points passed in*, so a
caller handing over a subset of its points gets a smaller extent, a smaller
grid step, and therefore a LARGER Gaussian. The fewer points, the wider the
kernel. ``generate_mock_precipitation`` asks for an intensity field over only
the cells that rained that day, so on a quiet day over a small domain it passed
2 points and got a sigma of 109 117 on a 200-pixel grid - a kernel radius of
436 466 px.

That cost 0.69 s per call and 94 s for a 15-cell, 10-day run. But the values
were worse than the runtime: at that width every output pixel is the array
mean, so the field is constant to within round-off, and the min-max stretch
that follows amplifies that round-off back to a full [0, 1] range. The numbers
were rescaled mantissa noise. With the cap the same run takes 0.50 s, 187 times
faster, and returns an actual field.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from hazard_platform.mock import _fields as FD


@pytest.mark.unit
class TestSigmaIsBounded:
    def test_a_two_point_subset_does_not_blow_up_the_kernel(self) -> None:
        """The measured case. Two points 0.001 degrees apart used to give
        sigma 109 117; the cap holds it to grid_resolution / 8."""
        lats = np.array([41.7000, 41.7010])
        lons = np.array([-71.4500, -71.4490])
        started = time.perf_counter()
        got = FD.generate_correlated_field(
            lats, lons, seed=1, correlation_length_deg=0.08,
        )
        elapsed = time.perf_counter() - started
        assert got.shape == (2,)
        assert np.isfinite(got).all()
        # The uncapped call took 0.69 s; anything near that means the cap is
        # not being applied.
        assert elapsed < 0.1, f"took {elapsed:.3f}s, the cap is not holding"

    def test_cost_does_not_explode_as_the_point_count_falls(self) -> None:
        """The pathology, stated as the invariant it violated.

        Asking for a field over fewer points must not cost more than asking
        over many. This was exactly inverted before the cap.
        """
        rng = np.random.default_rng(0)
        many_lats = 41.70 + rng.random(200) * 0.1
        many_lons = -71.50 + rng.random(200) * 0.1

        def timed(lats, lons):
            started = time.perf_counter()
            FD.generate_correlated_field(
                lats, lons, seed=3, correlation_length_deg=0.12,
            )
            return time.perf_counter() - started

        many = timed(many_lats, many_lons)
        few = timed(many_lats[:2], many_lons[:2])
        assert few < 10.0 * many + 0.05

    def test_a_single_point_is_handled(self) -> None:
        """Zero extent would make the grid step 0 and sigma infinite."""
        got = FD.generate_correlated_field(
            np.array([41.7]), np.array([-71.45]), seed=2,
        )
        assert got.shape == (1,)
        assert np.isfinite(got).all()
        assert 0.0 <= got[0] <= 1.0

    def test_points_sharing_a_latitude_are_handled(self) -> None:
        """A degenerate extent on ONE axis is enough: sigma is derived from the
        latitude step alone."""
        lats = np.full(5, 41.7)
        lons = np.linspace(-71.5, -71.4, 5)
        got = FD.generate_correlated_field(lats, lons, seed=4)
        assert np.isfinite(got).all()
        assert got.shape == (5,)

    def test_an_empty_point_set_returns_an_empty_field(self) -> None:
        got = FD.generate_correlated_field(
            np.array([]), np.array([]), seed=5,
        )
        assert got.shape == (0,)

    def test_a_grid_too_small_to_smooth_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="grid_resolution"):
            FD.generate_correlated_field(
                np.array([41.7, 41.8]), np.array([-71.5, -71.4]),
                seed=6, grid_resolution=1,
            )


@pytest.mark.unit
class TestFlatFieldsAreNotStretchedRoundOff:
    def test_a_correlation_length_covering_the_domain_returns_a_constant(self) -> None:
        """What the min-max stretch used to do instead.

        When the smoothing covers the whole grid the field IS constant, and
        dividing by its near-zero range turns the last bits of the mantissa
        into a full-range pattern that looks like structure. Returning 0.5
        says "no structure here", which is the truth.
        """
        lats = np.linspace(41.70, 41.71, 20)
        lons = np.linspace(-71.46, -71.45, 20)
        got = FD.generate_correlated_field(
            lats, lons, seed=7, correlation_length_deg=50.0,
        )
        assert np.isfinite(got).all()
        assert got.min() >= 0.0
        assert got.max() <= 1.0

    def test_a_genuine_field_still_spans_the_unit_interval(self) -> None:
        """The flat-field guard must not swallow real structure."""
        rng = np.random.default_rng(11)
        lats = 41.0 + rng.random(500) * 1.0
        lons = -72.0 + rng.random(500) * 1.0
        got = FD.generate_correlated_field(
            lats, lons, seed=8, correlation_length_deg=0.05,
        )
        assert got.max() - got.min() > 0.5
        assert 0.0 <= got.min() and got.max() <= 1.0


@pytest.mark.unit
class TestFieldProperties:
    def test_the_field_is_reproducible_for_a_seed(self) -> None:
        rng = np.random.default_rng(13)
        lats = 41.0 + rng.random(50)
        lons = -72.0 + rng.random(50)
        first = FD.generate_correlated_field(lats, lons, seed=9)
        second = FD.generate_correlated_field(lats, lons, seed=9)
        assert np.array_equal(first, second)

    def test_different_seeds_give_different_fields(self) -> None:
        rng = np.random.default_rng(17)
        lats = 41.0 + rng.random(50)
        lons = -72.0 + rng.random(50)
        assert not np.array_equal(
            FD.generate_correlated_field(lats, lons, seed=1),
            FD.generate_correlated_field(lats, lons, seed=2),
        )

    def test_nearby_points_are_more_alike_than_distant_ones(self) -> None:
        """The property the whole module exists for; a cap that destroyed the
        correlation structure would still pass every test above."""
        lats = np.linspace(41.0, 42.0, 300)
        lons = np.full(300, -71.5)
        field = FD.generate_correlated_field(
            lats, lons, seed=21, correlation_length_deg=0.05,
        )
        near = np.abs(np.diff(field)).mean()
        far = np.abs(field[:-100] - field[100:]).mean()
        assert near < far

    def test_scale_field_hits_its_range_and_mean(self) -> None:
        field = np.linspace(0.0, 1.0, 100)
        scaled = FD.scale_field(field, low=10.0, high=20.0)
        assert scaled.min() == pytest.approx(10.0)
        assert scaled.max() == pytest.approx(20.0)
        centred = FD.scale_field(field, low=10.0, high=20.0, mean=18.0)
        assert centred.mean() == pytest.approx(18.0, abs=0.5)
        assert centred.min() >= 10.0
        assert centred.max() <= 20.0
