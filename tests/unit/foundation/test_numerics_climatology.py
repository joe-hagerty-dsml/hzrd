"""Tests for climatology-referenced normalization.

The property under test is run-invariance, which is what separates a ranking
from a measurement. A min-max normalization is built on extreme order
statistics, so one unusual value rescales everything else and the same physical
conditions score differently in a different run; that is what blocks calibration
across this platform.

The numbers asserted here were measured, and they carry an uncomfortable part:
the invariance only becomes exact when the caller SUPPLIES a reference. Deriving
the climatology from the data being normalized is only partly better than the
min-max it replaces.
"""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.numerics import kernels as N


def _series(n: int = 600, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    months = np.tile(np.arange(1, 13), n // 12)
    return rng.normal(10.0, 3.0, n), months


@pytest.mark.unit
class TestRunInvariance:
    def test_a_supplied_reference_is_exactly_run_invariant(self) -> None:
        """The property the whole change exists for.

        Normalizing a subset must give the same values as normalizing the whole,
        because the map is fixed rather than derived from the sample.
        """
        values, months = _series()
        mean, std = N.monthly_moments(values, months)
        subset = slice(0, 200)
        whole = N.climatological_normalize(
            values, months, reference_mean=mean, reference_std=std,
        )[subset]
        part = N.climatological_normalize(
            values[subset], months[subset],
            reference_mean=mean, reference_std=std,
        )
        assert np.allclose(whole, part, equal_nan=True, atol=0.0)

    def test_min_max_is_NOT_run_invariant(self) -> None:
        """The defect, asserted so the comparison is not rhetorical."""
        values, _months = _series()
        subset = slice(0, 200)
        whole = N.min_max_normalize(values)[subset]
        part = N.min_max_normalize(values[subset])
        assert not np.allclose(whole, part, atol=1e-3)

    def test_a_supplied_reference_is_immune_to_an_outlier(self) -> None:
        """One extreme value must not move any other value.

        Under min-max it moves them by up to 0.98 - the scale collapses onto
        the outlier - which is the single clearest statement of why an index
        built this way cannot be calibrated.
        """
        values, months = _series()
        mean, std = N.monthly_moments(values, months)
        spoiled = values.copy()
        spoiled[5] = 1000.0
        others = np.ones(values.size, dtype=bool)
        others[5] = False

        def _shift(fn) -> float:
            return float(np.nanmax(np.abs(fn(spoiled)[others] - fn(values)[others])))

        referenced = _shift(
            lambda v: N.climatological_normalize(
                v, months, reference_mean=mean, reference_std=std,
            ),
        )
        min_max = _shift(N.min_max_normalize)
        assert referenced == pytest.approx(0.0, abs=1e-12)
        assert min_max > 0.5, f"min-max only shifted by {min_max:.3f}"

    def test_the_in_run_path_is_only_PARTLY_better(self) -> None:
        """Recorded because it is easy to oversell.

        Deriving the climatology from the data still leaves an outlier moving
        every other value by about a third of the range - better than 0.98, and
        nowhere near the immunity a supplied reference gives. Swapping the
        function in without building a baseline buys much less than it looks.
        """
        values, months = _series()
        spoiled = values.copy()
        spoiled[5] = 1000.0
        others = np.ones(values.size, dtype=bool)
        others[5] = False
        in_run = float(np.nanmax(np.abs(
            N.climatological_normalize(spoiled, months)[others]
            - N.climatological_normalize(values, months)[others],
        )))
        assert 0.05 < in_run < 0.6, (
            f"in-run climatology shifted by {in_run:.3f}; it should be clearly "
            f"better than min-max's 0.98 and clearly worse than immunity"
        )


@pytest.mark.unit
class TestBehaviour:
    def test_output_is_bounded_and_monotone(self) -> None:
        values, months = _series()
        out = N.climatological_normalize(values, months)
        finite = out[np.isfinite(out)]
        assert (finite >= 0.0).all() and (finite <= 1.0).all()
        # a larger input in the same month must not score lower
        month_one = months == 1
        order = np.argsort(values[month_one])
        ranked = out[month_one][order]
        assert np.all(np.diff(ranked[np.isfinite(ranked)]) >= -1e-12)

    def test_the_climatological_mean_maps_to_one_half(self) -> None:
        """A value exactly at its monthly mean has no anomaly."""
        months = np.array([1, 1, 1, 1])
        values = np.array([5.0, 5.0, 5.0, 5.0])
        mean = {1: 5.0}
        std = {1: 2.0}
        out = N.climatological_normalize(
            values, months, reference_mean=mean, reference_std=std,
        )
        assert np.allclose(out, 0.5)

    def test_a_month_with_no_climatology_is_NaN_not_average(self) -> None:
        """Returning 0.5 would assert "average", which the data does not
        support; NaN says the term is unavailable."""
        out = N.climatological_normalize(
            np.array([3.0]), np.array([7]),
            reference_mean={1: 0.0}, reference_std={1: 1.0},
        )
        assert np.isnan(out[0])

    def test_a_degenerate_climatological_std_is_NaN_not_infinite(self) -> None:
        out = N.climatological_normalize(
            np.array([3.0]), np.array([1]),
            reference_mean={1: 0.0}, reference_std={1: 0.0},
        )
        assert np.isnan(out[0])

    def test_spread_widens_the_mapping(self) -> None:
        values = np.array([14.0])
        months = np.array([1])
        mean, std = {1: 10.0}, {1: 2.0}
        tight = N.climatological_normalize(
            values, months, reference_mean=mean, reference_std=std, spread=1.0,
        )[0]
        wide = N.climatological_normalize(
            values, months, reference_mean=mean, reference_std=std, spread=4.0,
        )[0]
        assert tight > wide > 0.5

    def test_mismatched_shapes_and_bad_spread_are_refused(self) -> None:
        with pytest.raises(ValueError, match="shape mismatch"):
            N.climatological_normalize(np.array([1.0, 2.0]), np.array([1]))
        with pytest.raises(ValueError, match="spread must be positive"):
            N.climatological_normalize(
                np.array([1.0]), np.array([1]), spread=0.0,
            )


@pytest.mark.unit
class TestMonthlyMoments:
    def test_moments_are_per_calendar_month(self) -> None:
        values = np.array([1.0, 3.0, 10.0, 12.0])
        months = np.array([1, 1, 7, 7])
        mean, std = N.monthly_moments(values, months)
        assert mean[1] == pytest.approx(2.0)
        assert mean[7] == pytest.approx(11.0)
        assert std[1] == pytest.approx(1.0)

    def test_nans_are_ignored_not_propagated(self) -> None:
        mean, _std = N.monthly_moments(
            np.array([2.0, np.nan, 4.0]), np.array([1, 1, 1]),
        )
        assert mean[1] == pytest.approx(3.0)

    def test_an_all_nan_month_is_absent_rather_than_zero(self) -> None:
        mean, std = N.monthly_moments(
            np.array([np.nan, np.nan]), np.array([2, 2]),
        )
        assert 2 not in mean
        assert 2 not in std
