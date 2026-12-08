"""Tests for the line slap model kernels (Section 5H)."""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.temporal import (
    rolling as temporal_rolling,
)
from hazard_platform.hazards.line_slap_support import kernels


class TestSigmoid:
    def test_zero_center(self):
        assert kernels.sigmoid(np.array([0.0]))[0] == pytest.approx(0.5)

    def test_bounded(self):
        z = np.linspace(-1000, 1000, 200)
        r = kernels.sigmoid(z)
        assert (r >= 0).all() and (r <= 1).all()

    def test_monotonic(self):
        z = np.linspace(-5, 5, 50)
        r = kernels.sigmoid(z)
        assert np.all(np.diff(r) > 0)


class TestProbability:
    """Gated on an asymmetric release, because a clash needs one.

    These two passed throughout the period when a bare conductor in a
    steady 11 m/s wind carried a 10 % clash probability, because neither
    fed an asymmetry - the signature took only ``ls_base``, so there was
    none to feed. Bounded and monotonic in the wrong variables.
    """

    def test_bounded(self):
        base = np.linspace(0.0, 1.0, 20)
        r = kernels.line_slap_probability(base, np.ones(20))
        assert (r >= 0).all() and (r <= 1).all()

    def test_monotonic_in_the_base_given_an_asymmetric_release(self):
        base = np.linspace(0.0, 1.0, 20)
        r = kernels.line_slap_probability(base, np.ones(20))
        assert np.all(np.diff(r) > 0)

    def test_no_asymmetric_release_means_no_clash(self):
        """THE DEFECT, pinned. Wind alone does not make subconductors clash.

        Measured before the gate: a real release and plain wind were
        separated by 1.011x on this quantity, while
        ``asymmetric_loading_support`` itself was 0.1437 against exactly
        0.0 - the only one of five baseline terms that could tell them
        apart, outvoted by four wind and thermal quantities.
        """
        r = kernels.line_slap_probability(np.ones(5), np.zeros(5))
        assert np.all(r == 0.0)

    def test_zero_base_means_no_clash_however_asymmetric(self):
        """And the floor the squash used to leave: sigma(6*(0-0.5)) = 0.0474."""
        r = kernels.line_slap_probability(np.zeros(5), np.ones(5))
        assert np.all(r == 0.0)

    def test_it_scales_with_how_uneven_the_release_was(self):
        """The gate is the asymmetry itself, not a presence threshold.

        Same form ``frost_heave.thaw_weakening_index`` uses for ice
        richness. No double-count: ``line_slap_intensity`` scales by the
        ice and snow LOAD, a different quantity from how unevenly it came
        off.
        """
        r = kernels.line_slap_probability(
            np.full(3, 0.8), np.array([0.0, 0.5, 1.0]),
        )
        assert r == pytest.approx([0.0, 0.4, 0.8])


class TestIntensity:
    def test_product(self):
        r = kernels.line_slap_intensity(np.array([0.6]), np.array([0.4]))
        assert r[0] == pytest.approx(0.24)

    def test_zero_on_zero_load(self):
        r = kernels.line_slap_intensity(
            np.array([0.9, 0.9]), np.array([0.0, 1.0]),
        )
        assert r[0] == 0.0
        assert r[1] == pytest.approx(0.9)


class TestCombineStates:
    def test_weighted_combine(self):
        r = kernels.combine_states(
            np.array([1.0]), np.array([0.0]),
            ice_weight=0.6, snow_weight=0.4,
        )
        assert r[0] == pytest.approx(0.6)

    def test_nan_safe(self):
        r = kernels.combine_states(
            np.array([np.nan, 0.5]), np.array([0.5, np.nan]),
        )
        assert not np.any(np.isnan(r))


class TestLoadNormalization:
    def test_min_max(self):
        r = kernels.normalize_load_min_max(np.array([0.0, 0.5, 1.0]))
        assert r[0] == 0.0 and r[2] == 1.0

    def test_min_max_constant(self):
        r = kernels.normalize_load_min_max(np.array([0.5, 0.5]))
        assert (r == 0.5).all()

    def test_saturation(self):
        r = kernels.normalize_load_saturation(np.array([0.0, 0.75, 2.0]),
                                              saturation=1.5)
        assert r[0] == 0.0
        assert r[1] == pytest.approx(0.5)
        assert r[2] == 1.0

    def test_saturation_raises(self):
        with pytest.raises(ValueError):
            kernels.normalize_load_saturation(np.array([1.0]), 0.0)


class TestTemporalOps:
    def test_rolling_mean(self):
        r = kernels.rolling_mean(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), 3)
        assert r[2] == pytest.approx(2.0)
        assert r[4] == pytest.approx(4.0)
        assert np.isnan(r[0]) and np.isnan(r[1])

    def test_rolling_max(self):
        r = kernels.rolling_max(np.array([1, 5, 3, 8, 2], dtype=float), 3)
        assert r[2] == 5.0 and r[4] == 8.0

    def test_cumulative_sum(self):
        r = kernels.cumulative_line_slap_opportunity(np.ones(5), 3)
        assert r[2] == 3.0 and r[4] == 3.0

    def test_exceedance_count(self):
        r = kernels.rolling_exceedance_count(
            np.array([0.1, 0.6, 0.2, 0.8, 0.9]), 3, 0.5,
        )
        assert r[2] == 1.0
        assert r[4] == 2.0

    def test_persistence_favorable(self):
        x = np.array([0.1, 0.6, 0.9])
        assert kernels.persistence_favorable(x, 3, 0.5)[2] == pytest.approx(2.0)


class TestClimatology:
    def test_anomaly_sign(self):
        values = np.array([10.0, 5.0, 0.0])
        months = np.array([1, 1, 1], dtype=np.int32)
        clim = kernels.monthly_climatology(values, months)
        anom = kernels.anomaly(values, months, clim)
        assert anom[0] > 0 and anom[2] < 0

    def test_std_fallback_to_one(self):
        v = np.array([1.0])
        m = np.array([1], dtype=np.int32)
        std = kernels.monthly_climatology_std(v, m, min_obs=2)
        assert std[1] == 1.0

    def test_normalized_anomaly_units(self):
        a = np.array([2.0, -1.0])
        m = np.array([1, 1], dtype=np.int32)
        z = kernels.normalized_anomaly(a, m, {1: 0.5})
        assert z[0] == pytest.approx(4.0)

    def test_percentile_bounded(self):
        v = np.random.default_rng(0).random(100)
        r = kernels.empirical_percentile_rank(v)
        ok = r[~np.isnan(r)]
        assert (ok >= 0).all() and (ok <= 100).all()


class TestChronicFunctional:
    def test_monotonic(self):
        r = kernels.chronic_line_slap_functional(np.array([0.1, 0.3, 0.2, 0.5]))
        assert np.all(np.diff(r) >= 0)

    def test_kappa_effect(self):
        base = np.array([0.5, 0.5])
        k1 = kernels.chronic_line_slap_functional(base, kappa=1.0)
        k2 = kernels.chronic_line_slap_functional(base, kappa=2.0)
        assert k1[-1] > k2[-1]


class TestHazardIndex:
    def test_bounded(self):
        n = 30
        prob = np.random.default_rng(1).random(n)
        inten = np.random.default_rng(2).random(n)
        cum = np.random.default_rng(3).random(n)
        chronic = np.random.default_rng(4).random(n)
        anom = np.random.default_rng(5).random(n)
        r = kernels.line_slap_hazard_index(prob, inten, cum, chronic, anom)
        assert (r >= 0).all() and (r <= 1).all()

    def test_weights_renormalized(self):
        x = np.array([1.0])
        r = kernels.line_slap_hazard_index(
            x, x, x, x, x, b1=10.0, b2=0, b3=0, b4=0, b5=0,
        )
        assert r[0] > 0.5


class TestEnsembleExceedance:
    def test_count_based(self):
        r = kernels.ensemble_exceedance_probability(
            np.array([0.1, 0.9, 0.7, 0.2]), 0.5,
        )
        assert r == pytest.approx(0.5)

    def test_empty(self):
        r = kernels.ensemble_exceedance_probability(np.array([np.nan]), 0.5)
        assert np.isnan(r)


class TestLoadPropagation:
    def test_decay(self):
        r = kernels.propagate_antecedent_load(10.0, 3, decay_per_day=0.1)
        assert r[0] == 10.0
        assert r[1] == pytest.approx(9.0)
        assert r[2] == pytest.approx(8.1)


class TestPartialWindows:
    """The windowed aggregates accumulate over PARTIAL windows in spin-up.

    A plain trailing window is NaN for its first ``window - 1`` samples, and
    the composite support index reads that as zero opportunity - so the index
    steps on the day the window fills, an artifact of how much record
    precedes a day rather than of its weather.

    This pair is pinned at kernel level rather than through the pipeline:
    the precursor builders synthesize their own forcing from the domain mock
    instead of taking a met frame, so the constant-forcing fixture used by
    ``test_spinup_windows.py`` cannot reach them, and their indices move
    ~0.1 per day on that synthesized forcing - larger than any spin-up step.
    """

    def test_cumulative_opportunity_has_no_nan_spin_up(self):
        r = kernels.cumulative_line_slap_opportunity(np.ones(10), 7)
        assert not np.isnan(r).any()
        # Ramps 1..7 while the window fills, then holds.
        np.testing.assert_allclose(r[:7], np.arange(1.0, 8.0))
        np.testing.assert_allclose(r[7:], 7.0)

    def test_cumulative_opportunity_steady_state_matches_the_plain_sum(self):
        rng = np.random.default_rng(3)
        x = rng.random(40)
        np.testing.assert_array_equal(
            kernels.cumulative_line_slap_opportunity(x, 7)[6:],
            temporal_rolling.rolling_sum(x, window=7)[6:],
        )

    def test_persistence_favorable_has_no_nan_spin_up(self):
        rng = np.random.default_rng(4)
        x = rng.random(40)
        r = kernels.persistence_favorable(x, 7, 0.5)
        assert not np.isnan(r).any()
        np.testing.assert_array_equal(
            r[6:],
            temporal_rolling.rolling_exceedance_count(
                x, window=7, threshold=0.5,
            )[6:],
        )
