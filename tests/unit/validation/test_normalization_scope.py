"""A min-max normalised index is relative to its RUN, not to the world.

Every hazard index here ends in ``min_max_normalize``, which rescales
against the extremes present in that pipeline call. Two consequences were
measured on 2026-10-22 and neither was recorded before:

1. **Pooled validation is systematically depressed.** The validation
   harnesses run one county per pipeline call, so each county's index is
   normalised against its own extremes. Wind's index correlates with raw
   wind speed at a median Spearman of 1.0000 WITHIN a county and 0.8724
   pooled across 95 of them. Its pooled AUC shortfall against the baseline
   is -0.0254; scored per county it is -0.0005.

2. **The index is not comparable between places or runs**, which is what a
   hazard map needs it to be.

These tests pin the property on the kernel itself, so the behaviour is
documented where someone will meet it rather than only in a config comment.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import spearmanr

from hazard_platform.foundation.numerics.kernels import min_max_normalize


@pytest.mark.unit
class TestMinMaxIsRelativeToItsInput:
    def test_the_same_value_normalises_differently_in_two_domains(self) -> None:
        """The property, stated as plainly as it can be.

        10 m/s is the top of a calm county's range and the middle of a windy
        one's. After min-max it is 1.0 in the first and 0.5 in the second -
        the same weather, two different index values.
        """
        calm = min_max_normalize(np.array([0.0, 5.0, 10.0]))
        windy = min_max_normalize(np.array([0.0, 10.0, 20.0]))
        assert calm[-1] == pytest.approx(1.0)
        assert windy[1] == pytest.approx(0.5)

    def test_ordering_is_preserved_WITHIN_a_domain(self) -> None:
        """Which is why the per-cluster statistic is unaffected."""
        rng = np.random.default_rng(3)
        values = rng.uniform(0, 30, 500)
        assert spearmanr(values, min_max_normalize(values)).statistic == (
            pytest.approx(1.0)
        )

    def test_ordering_is_DESTROYED_across_independently_normalised_domains(
        self,
    ) -> None:
        """The artefact that depressed every pooled validation number.

        Two domains normalised separately, then pooled: the correlation with
        the underlying physical quantity falls well below 1, even though it
        is exactly 1 inside each domain.
        """
        rng = np.random.default_rng(5)
        calm = rng.uniform(0, 8, 400)          # a sheltered county
        windy = rng.uniform(0, 25, 400)        # an exposed one
        pooled_raw = np.concatenate([calm, windy])
        pooled_norm = np.concatenate([
            min_max_normalize(calm), min_max_normalize(windy),
        ])
        within = min(
            spearmanr(calm, min_max_normalize(calm)).statistic,
            spearmanr(windy, min_max_normalize(windy)).statistic,
        )
        across = spearmanr(pooled_raw, pooled_norm).statistic
        assert within == pytest.approx(1.0)
        assert across < 0.95, (
            f"within-domain Spearman {within:.4f} but pooled {across:.4f} - "
            "if pooled is no longer degraded this fixture no longer "
            "demonstrates the artefact it describes"
        )

    def test_a_fixed_reference_would_preserve_comparability(self) -> None:
        """The identified fix, asserted as a property rather than shipped.

        Dividing by a FIXED reference - for wind, the dynamic pressure at a
        design-level gust, which is how engineering codes express it - keeps
        the ordering across domains because the transform no longer depends
        on what happened to be in the run.
        """
        rng = np.random.default_rng(7)
        calm = rng.uniform(0, 8, 400)
        windy = rng.uniform(0, 25, 400)
        reference = 50.0
        pooled_raw = np.concatenate([calm, windy])
        pooled_fixed = np.concatenate([
            np.clip(calm / reference, 0, 1), np.clip(windy / reference, 0, 1),
        ])
        assert spearmanr(pooled_raw, pooled_fixed).statistic == (
            pytest.approx(1.0)
        )
