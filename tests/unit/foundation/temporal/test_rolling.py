"""Unit tests for foundation/temporal/rolling.py."""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.temporal import rolling


@pytest.mark.unit
class TestRollingMean:
    def test_basic_window(self) -> None:
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        out = rolling.rolling_mean(x, window=3)
        assert np.isnan(out[0])
        assert np.isnan(out[1])
        assert out[2] == pytest.approx(2.0)
        assert out[3] == pytest.approx(3.0)
        assert out[4] == pytest.approx(4.0)

    def test_nan_aware(self) -> None:
        x = np.array([1.0, np.nan, 3.0, 4.0])
        out = rolling.rolling_mean(x, window=3)
        # window [1, NaN, 3] => mean of {1, 3} = 2
        assert out[2] == pytest.approx(2.0)
        # window [NaN, 3, 4] => mean of {3, 4} = 3.5
        assert out[3] == pytest.approx(3.5)

    def test_window_too_large(self) -> None:
        out = rolling.rolling_mean(np.array([1.0, 2.0]), window=5)
        assert np.all(np.isnan(out))

    def test_invalid_window_raises(self) -> None:
        with pytest.raises(ValueError, match="positive int"):
            rolling.rolling_mean(np.array([1.0]), window=0)


@pytest.mark.unit
class TestRollingSum:
    def test_basic(self) -> None:
        x = np.array([1.0, 2.0, 3.0, 4.0])
        out = rolling.rolling_sum(x, window=2)
        assert np.isnan(out[0])
        assert out[1] == pytest.approx(3.0)
        assert out[2] == pytest.approx(5.0)
        assert out[3] == pytest.approx(7.0)


@pytest.mark.unit
class TestRollingMaxMin:
    def test_max(self) -> None:
        x = np.array([1.0, 5.0, 3.0, 2.0])
        out = rolling.rolling_max(x, window=2)
        assert out[1] == pytest.approx(5.0)
        assert out[2] == pytest.approx(5.0)
        assert out[3] == pytest.approx(3.0)

    def test_min(self) -> None:
        x = np.array([5.0, 1.0, 3.0, 2.0])
        out = rolling.rolling_min(x, window=2)
        assert out[1] == pytest.approx(1.0)
        assert out[2] == pytest.approx(1.0)
        assert out[3] == pytest.approx(2.0)


@pytest.mark.unit
class TestRollingStd:
    def test_constant_series_zero_std(self) -> None:
        x = np.array([3.0, 3.0, 3.0, 3.0])
        out = rolling.rolling_std(x, window=3)
        assert out[2] == pytest.approx(0.0)

    def test_basic(self) -> None:
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        out = rolling.rolling_std(x, window=3, ddof=0)
        # window [1,2,3] population std = sqrt(2/3)
        assert out[2] == pytest.approx(np.sqrt(2 / 3))


@pytest.mark.unit
class TestRollingExceedanceCount:
    def test_counts_strict_above(self) -> None:
        x = np.array([1.0, 5.0, 6.0, 4.0, 7.0])
        out = rolling.rolling_exceedance_count(x, window=3, threshold=4.0)
        # window [1,5,6] => 5,6 exceed => 2
        assert out[2] == pytest.approx(2.0)
        # window [5,6,4] => 5,6 exceed => 2 (4 is not strict)
        assert out[3] == pytest.approx(2.0)
        # window [6,4,7] => 6,7 => 2
        assert out[4] == pytest.approx(2.0)

    def test_nan_not_counted(self) -> None:
        x = np.array([1.0, np.nan, 5.0])
        out = rolling.rolling_exceedance_count(x, window=3, threshold=2.0)
        assert out[2] == pytest.approx(1.0)


@pytest.mark.unit
class TestRollingPercentile:
    def test_median(self) -> None:
        x = np.array([1.0, 5.0, 3.0, 2.0, 4.0])
        out = rolling.rolling_percentile(x, window=3, q=50.0)
        # window [1,5,3] median = 3
        assert out[2] == pytest.approx(3.0)
        # window [5,3,2] median = 3
        assert out[3] == pytest.approx(3.0)

    def test_invalid_q_raises(self) -> None:
        with pytest.raises(ValueError, match=r"q must be in"):
            rolling.rolling_percentile(np.array([1.0]), window=1, q=150.0)


@pytest.mark.unit
class TestRollingAnomaly:
    def test_basic(self) -> None:
        x = np.array([5.0, 6.0, 7.0])
        clim = np.array([4.0, 5.0, 6.0])
        out = rolling.rolling_anomaly(x, clim)
        assert out.tolist() == [1.0, 1.0, 1.0]

    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            rolling.rolling_anomaly(np.array([1.0, 2.0]), np.array([1.0]))


@pytest.mark.unit
class TestRollingCumulativeExposure:
    def test_simple_cumsum(self) -> None:
        x = np.array([1.0, 2.0, 3.0, 4.0])
        out = rolling.rolling_cumulative_exposure(x)
        assert out.tolist() == [1.0, 3.0, 6.0, 10.0]

    def test_fatigue_exponent(self) -> None:
        x = np.array([1.0, 2.0, 3.0])
        out = rolling.rolling_cumulative_exposure(x, exponent=2.0)
        assert out.tolist() == [1.0, 5.0, 14.0]

    def test_nan_treated_as_zero(self) -> None:
        x = np.array([1.0, np.nan, 3.0])
        out = rolling.rolling_cumulative_exposure(x)
        assert out.tolist() == [1.0, 1.0, 4.0]


# ---------------------------------------------------------------------------
# Panel semantics
# ---------------------------------------------------------------------------
#
# Every kernel accepts a ``(n_series, n_steps)`` panel with time on the
# last axis and reduces each series independently. The contract these
# tests pin is *equivalence*: row ``i`` of a panel result must equal the
# 1-D result for row ``i`` fed in alone. That is what lets a hazard
# pipeline swap a per-cell Python loop for one vectorized call.

# (callable, kwargs) for every kernel taking a single series + window.
_WINDOWED_KERNELS = [
    (rolling.rolling_mean, {"window": 3}),
    (rolling.rolling_sum, {"window": 3}),
    (rolling.rolling_max, {"window": 3}),
    (rolling.rolling_min, {"window": 3}),
    (rolling.rolling_std, {"window": 3}),
    (rolling.rolling_std, {"window": 3, "ddof": 0}),
    (rolling.rolling_exceedance_count, {"window": 3, "threshold": 2.5}),
    (rolling.rolling_percentile, {"window": 3, "q": 50.0}),
    (rolling.rolling_cumulative_exposure, {}),
    (rolling.rolling_cumulative_exposure, {"exponent": 2.0}),
    (rolling.rolling_sum_partial, {"window": 3}),
    (rolling.rolling_exceedance_count_partial, {"window": 3, "threshold": 2.5}),
    (rolling.rolling_mean_partial, {"window": 3}),
    (rolling.rolling_range_partial, {"window": 3}),
]


def _panel() -> np.ndarray:
    """A 4x7 panel exercising NaNs, ties, negatives and a constant row."""
    return np.array([
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        [5.0, np.nan, 3.0, 3.0, np.nan, 1.0, 9.0],
        [-2.0, -2.0, -2.0, 8.0, 0.0, -5.0, 2.0],
        [4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0],
    ])


def _ids() -> list[str]:
    return [
        f"{fn.__name__}-{'-'.join(f'{k}={v}' for k, v in kw.items()) or 'default'}"
        for fn, kw in _WINDOWED_KERNELS
    ]


@pytest.mark.unit
class TestPanelSemantics:
    @pytest.mark.parametrize(("fn", "kwargs"), _WINDOWED_KERNELS, ids=_ids())
    def test_panel_row_equals_same_row_alone(self, fn, kwargs) -> None:
        panel = _panel()
        got = fn(panel, **kwargs)
        assert got.shape == panel.shape
        for i in range(panel.shape[0]):
            expected = fn(panel[i], **kwargs)
            np.testing.assert_allclose(got[i], expected, equal_nan=True)

    @pytest.mark.parametrize(("fn", "kwargs"), _WINDOWED_KERNELS, ids=_ids())
    def test_one_row_panel_matches_flat_series(self, fn, kwargs) -> None:
        """A (1, n) panel must agree with the bare 1-D series."""
        series = _panel()[1]
        np.testing.assert_allclose(
            fn(series[None, :], **kwargs)[0],
            fn(series, **kwargs),
            equal_nan=True,
        )

    @pytest.mark.parametrize(("fn", "kwargs"), _WINDOWED_KERNELS, ids=_ids())
    def test_rows_do_not_leak_into_each_other(self, fn, kwargs) -> None:
        """Reordering rows permutes the output and nothing else."""
        panel = _panel()
        order = [2, 0, 3, 1]
        np.testing.assert_allclose(
            fn(panel[order], **kwargs),
            fn(panel, **kwargs)[order],
            equal_nan=True,
        )

    @pytest.mark.parametrize(("fn", "kwargs"), _WINDOWED_KERNELS, ids=_ids())
    def test_higher_rank_reduces_along_time(self, fn, kwargs) -> None:
        """Rank > 2 works too: time is always the last axis."""
        panel = _panel()
        cube = panel.reshape(2, 2, 7)
        got = fn(cube, **kwargs)
        assert got.shape == cube.shape
        np.testing.assert_allclose(
            got.reshape(4, 7), fn(panel, **kwargs), equal_nan=True,
        )

    def test_window_longer_than_time_axis_is_all_nan(self) -> None:
        """The short-circuit is on the time axis, not total size.

        A 4x7 panel has 28 elements, so a size-based check would wrongly
        decide a window of 9 fits.
        """
        out = rolling.rolling_mean(_panel(), window=9)
        assert out.shape == (4, 7)
        assert np.all(np.isnan(out))

    def test_partial_kernels_stay_defined_when_the_window_overruns(self) -> None:
        """The partial variants have no NaN spin-up, by definition.

        Where ``rolling_mean`` returns all-NaN for a window longer than the
        series, the partial kernels return the accumulation so far - which
        is the whole point of them.
        """
        panel = _panel()
        out = rolling.rolling_sum_partial(panel, window=9)
        assert out.shape == (4, 7)
        assert not np.isnan(out).any()
        # Row 0 is 1..7, so the running total with an overrunning window is
        # just the cumulative sum.
        np.testing.assert_array_equal(out[0], np.cumsum(panel[0]))

    def test_scalar_input_raises(self) -> None:
        with pytest.raises(ValueError, match="at least a 1-D series"):
            rolling.rolling_mean(np.float64(1.0), window=1)

    def test_cumulative_exposure_does_not_run_across_rows(self) -> None:
        """Each row keeps its own running total."""
        panel = np.array([[1.0, 2.0], [10.0, 20.0]])
        out = rolling.rolling_cumulative_exposure(panel)
        assert out.tolist() == [[1.0, 3.0], [10.0, 30.0]]

    def test_anomaly_is_elementwise_on_panels(self) -> None:
        panel = _panel()
        clim = np.zeros_like(panel) + 1.0
        np.testing.assert_allclose(
            rolling.rolling_anomaly(panel, clim), panel - 1.0, equal_nan=True,
        )


@pytest.mark.unit
class TestPartialWindows:
    """The ``*_partial`` variants: no NaN spin-up, identical steady state.

    These exist because a plain trailing window is undefined for its first
    ``window - 1`` samples, and a composite index downstream reads that as
    a zero contribution - so the index steps up on the day the window
    first fills. Measured at 0.095 of index in ``hazards.thermal_sag``
    before the fix, against ~0.001 for an ordinary day.
    """

    def test_no_nan_anywhere(self) -> None:
        panel = _panel()
        assert not np.isnan(rolling.rolling_sum_partial(panel, 3)).any()
        assert not np.isnan(
            rolling.rolling_exceedance_count_partial(panel, 3, 2.5),
        ).any()

    def test_head_is_the_accumulation_so_far(self) -> None:
        x = np.arange(1.0, 11.0)
        got = rolling.rolling_sum_partial(x, 5)
        # Days 1-4 have no full window; each is the sum of what exists.
        np.testing.assert_array_equal(got[:4], [1.0, 3.0, 6.0, 10.0])

    @pytest.mark.parametrize("window", [2, 3, 5, 7])
    def test_mean_and_range_steady_state_are_BITWISE_equal_too(
        self, window,
    ) -> None:
        """Same contract as the summing variants.

        The range partner is ``soil_state.moisture_cycle_amplitude``, which
        is ``nanmax - nanmin`` over the same windowed view; the partial form
        must reproduce it exactly once the window fills.
        """
        from hazard_platform.foundation.soil_state.kernels import (
            moisture_cycle_amplitude,
        )
        panel = np.random.default_rng(1).random((4, 60))
        np.testing.assert_array_equal(
            rolling.rolling_mean_partial(panel, window)[..., window - 1:],
            rolling.rolling_mean(panel, window)[..., window - 1:],
        )
        np.testing.assert_array_equal(
            rolling.rolling_range_partial(panel, window)[..., window - 1:],
            moisture_cycle_amplitude(panel, window=window)[..., window - 1:],
        )

    def test_range_is_zero_at_the_first_sample(self) -> None:
        """No swing can have been observed yet - 0, not NaN and not a guess."""
        got = rolling.rolling_range_partial(_panel(), window=30)
        np.testing.assert_array_equal(got[:, 0], np.zeros(4))

    def test_mean_partial_is_the_mean_of_what_exists(self) -> None:
        x = np.array([2.0, 4.0, 9.0, 1.0])
        np.testing.assert_allclose(
            rolling.rolling_mean_partial(x, 3),
            [2.0, 3.0, 5.0, 14.0 / 3.0],
        )

    def test_mean_partial_keeps_nan_for_an_all_nan_prefix(self) -> None:
        x = np.array([np.nan, np.nan, 3.0])
        got = rolling.rolling_mean_partial(x, 2)
        assert np.isnan(got[0]) and np.isnan(got[1])
        assert got[2] == 3.0

    @pytest.mark.parametrize("window", [1, 2, 3, 5, 7])
    def test_steady_state_is_BITWISE_equal_to_the_plain_kernel(
        self, window,
    ) -> None:
        """Not merely close.

        Differencing cumulative sums would be one operation cheaper and
        drifts in the last bits for float input, which would quietly break
        any parity test written against ``rolling_sum``. The steady state
        must come from the same windowed reduction.

        The fixture here is deliberately NOT ``_panel()``: its values are
        small integers, where a cumsum difference is exact and this test
        would have no teeth. A seeded float panel separates the two
        implementations on ~80% of entries (by ~4e-15, so an
        ``assert_allclose`` would not see it either).
        """
        panel = np.random.default_rng(0).random((4, 60))
        np.testing.assert_array_equal(
            rolling.rolling_sum_partial(panel, window)[..., window - 1:],
            rolling.rolling_sum(panel, window)[..., window - 1:],
        )
        np.testing.assert_array_equal(
            rolling.rolling_exceedance_count_partial(
                panel, window, 0.5,
            )[..., window - 1:],
            rolling.rolling_exceedance_count(
                panel, window, 0.5,
            )[..., window - 1:],
        )

    def test_nan_samples_contribute_zero(self) -> None:
        x = np.array([1.0, np.nan, 3.0, 4.0])
        np.testing.assert_array_equal(
            rolling.rolling_sum_partial(x, 2), [1.0, 1.0, 3.0, 7.0],
        )

    def test_exceedance_counts_strictly_above_and_skips_nan(self) -> None:
        x = np.array([3.0, 2.5, np.nan, 9.0])
        np.testing.assert_array_equal(
            rolling.rolling_exceedance_count_partial(x, 4, 2.5),
            [1.0, 1.0, 1.0, 2.0],
        )

    @pytest.mark.parametrize("window", [0, -1, 2.5])
    def test_invalid_window_raises(self, window) -> None:
        with pytest.raises(ValueError, match="window"):
            rolling.rolling_sum_partial(np.arange(5.0), window)
        with pytest.raises(ValueError, match="window"):
            rolling.rolling_exceedance_count_partial(
                np.arange(5.0), window, 1.0,
            )

