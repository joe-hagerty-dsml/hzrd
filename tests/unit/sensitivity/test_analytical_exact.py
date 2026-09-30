"""The EXACT analytical models must agree with the production kernels.

Almost every entry in ``sensitivity.analytical`` is a deliberate surrogate: the
composite indices normalize against the whole panel, which has no closed form,
so the LaTeX on the dashboards is a simplification compared side-by-side with a
finite-difference derivative of the real kernel.

Two entries claim to be different - ``ice_accretion`` and ``corrosion_rate`` are
standards-based closed forms, so the equation rendered IS the equation that
runs. That claim is worth nothing unless it is checked, because a symbolic
transcription of a numpy kernel is exactly the kind of thing that drifts one
coefficient at a time. These tests evaluate both sides at the same inputs and
require agreement.
"""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.accretion import kernels as accretion
from hazard_platform.foundation.corrosivity import kernels as corrosivity
from hazard_platform.sensitivity.analytical import ANALYTICAL_MODELS, EXACT_MODELS


@pytest.mark.unit
class TestTheExactFlagIsHonest:
    def test_only_the_standards_based_models_claim_exactness(self) -> None:
        assert set(EXACT_MODELS) == {"ice_accretion", "corrosion_rate"}
        assert all(m.exact for m in EXACT_MODELS.values())

    def test_every_hazard_model_is_marked_as_a_surrogate(self) -> None:
        """A surrogate silently labelled exact would misrepresent the LaTeX."""
        for key, model in ANALYTICAL_MODELS.items():
            assert not model.exact, f"{key} claims exactness it cannot support"

    def test_the_two_registries_stay_separate(self) -> None:
        """The exact models must not leak into the hazard-keyed dict.

        Three guards require every ANALYTICAL_MODELS entry to have a matching
        parameter manifest; these entries have none, because they describe a
        quantity a hazard produces rather than the hazard index. Putting them
        there breaks all three - which is exactly what happened first time.
        """
        assert not (set(EXACT_MODELS) & set(ANALYTICAL_MODELS))


@pytest.mark.unit
class TestIceAccretionMatchesTheKernel:
    MODEL = "ice_accretion"

    @pytest.mark.parametrize(
        ("precip", "wind", "hours"),
        [(25.0, 0.0, 12.0), (25.0, 10.0, 12.0), (5.0, 3.0, 6.0),
         (60.0, 15.0, 24.0), (1.0, 1.0, 1.0)],
    )
    def test_the_symbolic_form_reproduces_the_kernel(
        self, precip, wind, hours,
    ) -> None:
        model = EXACT_MODELS[self.MODEL]
        symbolic = model.evaluate({
            "freezing_precipitation_mm": precip,
            "wind_speed_mps": wind,
            "accretion_hours": hours,
        })
        produced = accretion.equivalent_radial_ice_mm(
            np.array([precip]), np.array([wind]), hours=hours,
        )[0]
        assert symbolic == pytest.approx(produced, rel=1e-9)

    def test_the_calm_closed_form_is_reproduced(self) -> None:
        """25 mm calm gives 25/(pi*0.9); if the symbolic form disagrees here the
        density or the pi is wrong."""
        model = EXACT_MODELS[self.MODEL]
        got = model.evaluate({
            "freezing_precipitation_mm": 25.0, "wind_speed_mps": 0.0,
            "accretion_hours": 12.0,
        })
        assert got == pytest.approx(25.0 / (np.pi * 0.9), rel=1e-9)

    def test_the_duration_derivative_is_POSITIVE(self) -> None:
        """The counterintuitive property, checked symbolically.

        For a fixed total depth a LONGER event accretes MORE, because liquid
        water content goes as (P/h)^0.846 and the wind term integrates to
        h^0.154. Anyone "fixing" this to the intuitive sign breaks the model,
        and here the sign comes from sympy rather than from a finite difference.
        """
        model = EXACT_MODELS[self.MODEL]
        slope = model.evaluate_partial("accretion_hours", {
            "freezing_precipitation_mm": 25.0, "wind_speed_mps": 10.0,
            "accretion_hours": 12.0,
        })
        assert slope > 0.0, f"dR/dh = {slope:.4f}, expected positive"

    def test_calm_accretion_does_not_depend_on_duration(self) -> None:
        model = EXACT_MODELS[self.MODEL]
        slope = model.evaluate_partial("accretion_hours", {
            "freezing_precipitation_mm": 25.0, "wind_speed_mps": 0.0,
            "accretion_hours": 12.0,
        })
        assert slope == pytest.approx(0.0, abs=1e-9)


@pytest.mark.unit
class TestCorrosionRateMatchesTheKernel:
    MODEL = "corrosion_rate"

    @pytest.mark.parametrize(
        ("so2", "chloride", "humidity", "temperature"),
        [(5.0, 3.0, 70.0, 12.0), (25.0, 10.0, 75.0, 12.0),
         (80.0, 5.0, 75.0, 15.0), (10.0, 100.0, 80.0, 15.0),
         (15.0, 500.0, 82.0, 18.0)],
    )
    def test_the_symbolic_form_reproduces_the_kernel(
        self, so2, chloride, humidity, temperature,
    ) -> None:
        """Only above 10 C: the symbolic form uses that branch of f_St."""
        model = EXACT_MODELS[self.MODEL]
        symbolic = model.evaluate({
            "sulfur_deposition_mg_m2_day": so2,
            "chloride_deposition_mg_m2_day": chloride,
            "relative_humidity_mean_pct": humidity,
            "temperature_mean_c": temperature,
        })
        produced = corrosivity.first_year_rate_um_yr(
            np.array([so2]), np.array([chloride]),
            np.array([humidity]), np.array([temperature]),
        )[0]
        assert symbolic == pytest.approx(produced, rel=1e-9)

    def test_it_does_NOT_match_below_ten_degrees(self) -> None:
        """Recorded rather than hidden.

        ``f_St`` changes sign at 10 C and the symbolic form takes the upper
        branch, so below 10 C it deliberately disagrees with the kernel. A
        reader of the dashboard equation needs to know that, and a future
        author needs to know the disagreement is intentional.
        """
        model = EXACT_MODELS[self.MODEL]
        symbolic = model.evaluate({
            "sulfur_deposition_mg_m2_day": 20.0,
            "chloride_deposition_mg_m2_day": 5.0,
            "relative_humidity_mean_pct": 75.0,
            "temperature_mean_c": 2.0,
        })
        produced = corrosivity.first_year_rate_um_yr(
            np.array([20.0]), np.array([5.0]), np.array([75.0]), np.array([2.0]),
        )[0]
        assert symbolic != pytest.approx(produced, rel=1e-3)

    def test_both_pathways_add(self) -> None:
        model = EXACT_MODELS[self.MODEL]
        base = {"relative_humidity_mean_pct": 78.0, "temperature_mean_c": 14.0}
        sulfur = model.evaluate({
            **base, "sulfur_deposition_mg_m2_day": 80.0,
            "chloride_deposition_mg_m2_day": 0.0,
        })
        chloride = model.evaluate({
            **base, "sulfur_deposition_mg_m2_day": 0.0,
            "chloride_deposition_mg_m2_day": 300.0,
        })
        both = model.evaluate({
            **base, "sulfur_deposition_mg_m2_day": 80.0,
            "chloride_deposition_mg_m2_day": 300.0,
        })
        assert both == pytest.approx(sulfur + chloride, rel=1e-9)

    def test_the_humidity_derivative_is_positive(self) -> None:
        model = EXACT_MODELS[self.MODEL]
        slope = model.evaluate_partial("relative_humidity_mean_pct", {
            "sulfur_deposition_mg_m2_day": 20.0,
            "chloride_deposition_mg_m2_day": 50.0,
            "relative_humidity_mean_pct": 75.0,
            "temperature_mean_c": 14.0,
        })
        assert slope > 0.0
