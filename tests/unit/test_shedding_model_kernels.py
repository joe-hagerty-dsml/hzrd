"""Tests for the snow shedding model kernels (Section 5F)."""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.temporal import (
    rolling as temporal_rolling,
)
from hazard_platform.hazards.snow_shedding import kernels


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


class TestSheddingProbability:
    """Gated on the antecedent load: you cannot shed what is not there.

    These two passed throughout the period when a bare conductor carried a
    7.3 % shedding probability, because neither fed a load - the signature
    took only ``shed_base``, so there was no load to feed. A bounded,
    monotonic function of the wrong variables.
    """

    def test_bounded(self):
        base = np.linspace(0.0, 1.0, 20)
        r = kernels.shedding_probability(base, np.ones(20))
        assert (r >= 0).all() and (r <= 1).all()

    def test_monotonic_in_the_trigger_when_a_load_is_present(self):
        base = np.linspace(0.0, 1.0, 20)
        r = kernels.shedding_probability(base, np.ones(20))
        assert np.all(np.diff(r) > 0)

    def test_no_load_means_no_shedding_however_favourable(self):
        """THE DEFECT, pinned. Perfect release weather, nothing on the line.

        Measured before the gate: a warm snow-free spell outranked a thaw
        following a loading storm, 0.78 to 1, on this very quantity.
        """
        r = kernels.shedding_probability(np.ones(5), np.zeros(5))
        assert np.all(r == 0.0)

    def test_zero_trigger_means_no_shedding_however_loaded(self):
        """The other necessary half, and where the old floor showed.

        ``sigma(6*(sigma(5*(0-0.5)) - 0.5))`` is 0.0728, so a fully loaded
        conductor with no release trigger at all used to read 7.3 %.
        """
        r = kernels.shedding_probability(np.zeros(5), np.ones(5))
        assert np.all(r == 0.0)

    def test_the_gate_is_presence_not_magnitude(self):
        """It saturates at a sheddable load, so magnitude is not counted twice.

        ``shedding_intensity`` already multiplies by the load normalised
        against ``load_saturation_kg_m2``; if this scaled with magnitude
        too, intensity would be quadratic in the load.
        """
        gate = kernels.load_presence_gate(
            np.array([0.0, 0.5, 1.0, 5.0, 40.0]), presence_load_kg_m2=1.0,
        )
        assert gate.tolist() == [0.0, 0.5, 1.0, 1.0, 1.0]

    def test_a_non_positive_presence_reference_raises(self):
        with pytest.raises(ValueError, match="presence_load_kg_m2"):
            kernels.load_presence_gate(np.ones(3), presence_load_kg_m2=0.0)


class TestSheddingIntensity:
    def test_product(self):
        r = kernels.shedding_intensity(np.array([0.5]), np.array([0.4]))
        assert r[0] == pytest.approx(0.2)

    def test_bounded_and_zero_on_zero_load(self):
        r = kernels.shedding_intensity(
            np.array([0.9, 0.9]), np.array([0.0, 1.0]),
        )
        assert r[0] == 0.0
        assert r[1] == pytest.approx(0.9)


class TestLoadNormalization:
    def test_min_max(self):
        r = kernels.normalize_load_min_max(np.array([0.0, 10.0, 20.0]))
        assert r[0] == 0.0 and r[2] == 1.0 and r[1] == 0.5

    def test_min_max_constant(self):
        r = kernels.normalize_load_min_max(np.array([5.0, 5.0]))
        assert (r == 0.5).all()

    def test_saturation(self):
        r = kernels.normalize_load_saturation(np.array([0.0, 20.0, 100.0]),
                                              saturation_kg_m2=40.0)
        assert r[0] == 0.0
        assert r[1] == pytest.approx(0.5)
        assert r[2] == 1.0

    def test_saturation_raises_on_zero(self):
        with pytest.raises(ValueError):
            kernels.normalize_load_saturation(np.array([1.0]), 0.0)


class TestTemporalOperators:
    def test_rolling_mean(self):
        r = kernels.rolling_mean(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), 3)
        assert r[2] == pytest.approx(2.0)
        assert r[4] == pytest.approx(4.0)
        assert np.isnan(r[0]) and np.isnan(r[1])

    def test_rolling_max(self):
        r = kernels.rolling_max(np.array([1, 5, 3, 8, 2], dtype=float), 3)
        assert r[2] == 5.0 and r[4] == 8.0

    def test_cumulative_sum(self):
        r = kernels.cumulative_shedding_opportunity(np.ones(5), 3)
        assert r[2] == 3.0 and r[4] == 3.0

    def test_exceedance_count(self):
        r = kernels.rolling_exceedance_count(
            np.array([0.1, 0.6, 0.2, 0.8, 0.9]), 3, 0.5,
        )
        assert r[2] == 1.0
        assert r[4] == 2.0

    def test_persistence_favorable_matches_exceedance(self):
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
        values = np.array([1.0])
        months = np.array([1], dtype=np.int32)
        std = kernels.monthly_climatology_std(values, months, min_obs=2)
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
        r = kernels.chronic_shedding_functional(np.array([0.1, 0.3, 0.2, 0.5]))
        assert np.all(np.diff(r) >= 0)

    def test_kappa_effect(self):
        base = np.array([0.5, 0.5])
        k1 = kernels.chronic_shedding_functional(base, kappa=1.0)
        k2 = kernels.chronic_shedding_functional(base, kappa=2.0)
        # With kappa > 1 and values < 1, result shrinks
        assert k1[-1] > k2[-1]


class TestHazardIndex:
    def test_bounded(self):
        n = 30
        prob = np.random.default_rng(1).random(n)
        inten = np.random.default_rng(2).random(n)
        cum = np.random.default_rng(3).random(n)
        chronic = np.random.default_rng(4).random(n)
        anom = np.random.default_rng(5).random(n)
        r = kernels.shedding_hazard_index(prob, inten, cum, chronic, anom)
        assert (r >= 0).all() and (r <= 1).all()

    def test_weights_renormalized(self):
        x = np.array([1.0])
        # Heavy weight on prob alone
        r = kernels.shedding_hazard_index(x, x, x, x, x,
                                          b1=10.0, b2=0, b3=0, b4=0, b5=0)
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
        r = kernels.cumulative_shedding_opportunity(np.ones(10), 7)
        assert not np.isnan(r).any()
        # Ramps 1..7 while the window fills, then holds.
        np.testing.assert_allclose(r[:7], np.arange(1.0, 8.0))
        np.testing.assert_allclose(r[7:], 7.0)

    def test_cumulative_opportunity_steady_state_matches_the_plain_sum(self):
        rng = np.random.default_rng(3)
        x = rng.random(40)
        np.testing.assert_array_equal(
            kernels.cumulative_shedding_opportunity(x, 7)[6:],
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


class TestHazardIndexComposition:
    """The five index terms, which carried every pre-eec7f5b defect.

    This hazard never received the corrections applied to seven others:
    per-run min-max on all five terms, an unbounded chronic cumsum, an
    anomaly term that is identically zero, and a final sigmoid squash.
    """

    def test_zero_forcing_returns_exactly_zero(self):
        """What the squash cost: sigma(6*(0-0.5)) = 0.0474.

        A cell with every term at zero used to read 4.7 % hazard.
        """
        z = kernels.shedding_hazard_index(
            np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3),
        )
        assert np.all(z == 0.0)

    def test_full_forcing_returns_one(self):
        """Removing the squash must not cost the top of the range either."""
        z = kernels.shedding_hazard_index(
            np.ones(3), np.ones(3), np.ones(3), np.ones(3), np.ones(3),
        )
        assert z == pytest.approx(np.ones(3))

    def test_it_is_a_weighted_mean_of_its_terms(self):
        z = kernels.shedding_hazard_index(
            np.array([1.0]), np.array([0.0]), np.array([0.0]),
            np.array([0.0]), np.array([0.0]),
            b1=0.55, b2=0.25, b3=0.20, b4=0.0, b5=0.0,
        )
        assert z[0] == pytest.approx(0.55)

    def test_the_dead_sigmoid_parameters_are_gone(self):
        """A knob that looks live and is not misleads whoever tunes next."""
        from hazard_platform.hazards.snow_shedding.config import (
            HazardIndexConfig,
            SheddingBaselineConfig,
            SheddingProbabilityConfig,
        )

        for cls in (HazardIndexConfig, SheddingBaselineConfig,
                    SheddingProbabilityConfig):
            cfg = cls()
            assert not hasattr(cfg, "sigmoid_scale"), cls.__name__
            assert not hasattr(cfg, "sigmoid_center"), cls.__name__
        with pytest.raises(TypeError):
            kernels.shedding_hazard_index(
                np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2),
                np.zeros(2), scale=6.0, center=0.5,
            )

    def test_the_chronic_and_anomaly_terms_carry_no_weight(self):
        """Both are structurally unusable, for different reasons.

        The chronic functional is an unbounded ``cumsum``, so it is monotone
        in the LENGTH OF THE RECORD - measured, it reached 1.05, above the
        unit interval every other term lives in, and ranked a warm snow-free
        spell above a thaw after a loading storm purely because that cell had
        accumulated longer. The anomaly was identically 0.00000 in every
        regime, so 0.15 of the weight could not move the answer at all.
        """
        from hazard_platform.hazards.snow_shedding.config import (
            HazardIndexConfig,
        )

        hi = HazardIndexConfig()
        assert hi.b4_chronic == 0.0
        assert hi.b5_anomaly == 0.0
        # THE SUM NEED NOT BE 1.0, and asserting that it must was the
        # error. ``shedding_hazard_index`` divides by the weight total, so
        # zeroing a term renormalises the rest proportionally and the
        # declared RELATIVE balance is what matters. An earlier version of
        # this test required a sum of 1.0, which forced a weight to be
        # bumped by hand to absorb the freed amount - gratuitous
        # hand-weighting that altered the balance for no reason.
        assert hi.b1_probability == pytest.approx(0.30)
        assert hi.b2_intensity == pytest.approx(0.25)
        assert hi.b3_cumulative == pytest.approx(0.20)
        z = kernels.shedding_hazard_index(
            np.ones(1), np.ones(1), np.ones(1), np.zeros(1), np.zeros(1),
            b1=hi.b1_probability, b2=hi.b2_intensity, b3=hi.b3_cumulative,
            b4=hi.b4_chronic, b5=hi.b5_anomaly,
        )
        assert z[0] == pytest.approx(1.0), (
            "the index must still reach 1.0 at full forcing, which is what "
            "the internal renormalisation guarantees without any weight "
            "being adjusted by hand"
        )

    def test_an_unbounded_chronic_value_cannot_reach_the_index(self):
        """Its weight is zero, so even a value of 50 changes nothing.

        Pinned because the term is still EMITTED - it is a legitimate
        diagnostic - and only its index weight was removed.
        """
        args = (np.array([0.2]), np.array([0.2]), np.array([0.2]))
        low = kernels.shedding_hazard_index(*args, np.array([0.0]), np.zeros(1))
        high = kernels.shedding_hazard_index(*args, np.array([50.0]), np.zeros(1))
        assert low[0] == pytest.approx(high[0])


class TestBaselineWeights:
    """The five shedding-baseline weights, two of which were wrong.

    Measured on the conformance regimes with every weighting candidate
    scored on the p95 the claims use.
    """

    @staticmethod
    def _cfg():
        from hazard_platform.hazards.snow_shedding.config import (
            SheddingBaselineConfig,
        )
        return SheddingBaselineConfig()

    def test_the_declared_balance_is_preserved_not_the_sum(self):
        """The baseline divides by its weight total, so the SUM is free.

        Requiring a sum of 1.0 is what forced three weights to be bumped by
        hand when ``retention_loss`` was retired. The invariant that
        actually matters is the relative balance: temperature leading,
        radiation and wind equal behind it.
        """
        c = self._cfg()
        assert c.a1_temperature == pytest.approx(0.25)
        assert c.a2_radiation == pytest.approx(0.20)
        assert c.a3_wind == pytest.approx(0.20)
        assert c.a1_temperature > c.a2_radiation
        assert c.a2_radiation == pytest.approx(c.a3_wind)

    def test_retention_loss_carries_no_weight(self):
        """It is a FUNCTION of two terms already in the same sum.

        ``compute_retention_loss_support`` is
        ``w_T*temperature_trigger + w_R*radiation_trigger + w_H*dryness``,
        so weighting it counted temperature once directly and again inside
        it - measured at 0.878 Spearman with ``temperature_trigger``. A
        composite must not contain both a term and a function of it.
        """
        assert self._cfg().a5_retention_loss == 0.0

    def test_load_instability_keeps_its_weight(self):
        """Against an earlier objection of mine, and this records why.

        Its p95 is 0.00000 in all three regimes, which looks like the
        anomaly term that was retired for exactly that. It is not the same
        case: the anomaly was identically zero AND wrong-shaped, while this
        is right-shaped and merely quiet, because a sleeve becomes unstable
        and starts melting at the same moment. Being near-zero in every
        regime alike it changes no RATIO, and it is the only term in the
        baseline that knows whether the sleeve can let go at all.
        """
        assert self._cfg().a4_load_instability == pytest.approx(0.20)

    def test_the_three_release_mechanisms_keep_their_order(self):
        """Temperature leads, radiation and wind follow equally - the
        balance the retired weight was redistributed to preserve."""
        c = self._cfg()
        assert c.a1_temperature > c.a2_radiation
        assert c.a2_radiation == pytest.approx(c.a3_wind)
