"""Tests for the line slap model kernels (Section 5H)."""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.features.line_slap_support import kernels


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
    def test_bounded(self):
        base = np.linspace(0.0, 1.0, 20)
        r = kernels.line_slap_probability(base)
        assert (r >= 0).all() and (r <= 1).all()

    def test_monotonic(self):
        base = np.linspace(0.0, 1.0, 20)
        r = kernels.line_slap_probability(base)
        assert np.all(np.diff(r) > 0)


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
