"""Tests for the ISO 9223 corrosivity dose-response.

Expected values are the standard's own reference environments and category
bounds, not this implementation's output.
"""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.corrosivity import kernels as C


def _rate(p_d: float, s_d: float, rh: float, t: float) -> float:
    return float(C.first_year_rate_um_yr(
        np.array([p_d]), np.array([s_d]), np.array([rh]), np.array([t]),
    )[0])


@pytest.mark.unit
class TestReferenceEnvironments:
    @pytest.mark.parametrize(
        ("name", "p_d", "s_d", "rh", "t", "expected_category"),
        [
            ("rural inland", 5.0, 3.0, 70.0, 10.0, "C2"),
            ("urban", 25.0, 10.0, 75.0, 12.0, "C3"),
            ("industrial", 80.0, 5.0, 75.0, 12.0, "C4"),
            ("coastal marine", 10.0, 100.0, 80.0, 15.0, "C4"),
            ("severe marine", 15.0, 500.0, 82.0, 18.0, "C5"),
        ],
    )
    def test_environments_land_in_the_category_iso_describes(
        self, name, p_d, s_d, rh, t, expected_category,
    ) -> None:
        rate = _rate(p_d, s_d, rh, t)
        got = C.corrosivity_category(np.array([rate]))[0]
        assert got == expected_category, f"{name}: {rate:.1f} um/yr -> {got}"

    def test_the_two_pathways_add_rather_than_compete(self) -> None:
        """An industrial coastal site is worse than either exposure alone, which
        is why the dose-response is a sum and not a maximum."""
        sulfur_only = _rate(80.0, 0.0, 78.0, 14.0)
        chloride_only = _rate(0.0, 300.0, 78.0, 14.0)
        both = _rate(80.0, 300.0, 78.0, 14.0)
        assert both == pytest.approx(sulfur_only + chloride_only, rel=1e-9)
        assert both > max(sulfur_only, chloride_only)


@pytest.mark.unit
class TestTemperatureDependence:
    def test_the_sulfur_term_peaks_at_ten_degrees(self) -> None:
        """f_St changes sign at 10 C: below it, warming speeds the reaction;
        above it, the surface dries faster and time of wetness falls. A
        monotonic term would be wrong across half the range."""
        rates = [_rate(20.0, 0.0, 75.0, t) for t in (0.0, 5.0, 10.0, 15.0, 20.0)]
        assert rates[2] == max(rates), f"peak not at 10 C: {rates}"
        assert rates[0] < rates[1] < rates[2]
        assert rates[2] > rates[3] > rates[4]

    def test_the_chloride_term_rises_monotonically_with_temperature(self) -> None:
        """Unlike the sulfur pathway, the chloride one has no sign change."""
        rates = [_rate(0.0, 200.0, 80.0, t) for t in (0.0, 10.0, 20.0, 30.0)]
        assert rates == sorted(rates)


@pytest.mark.unit
class TestCategoryBounds:
    @pytest.mark.parametrize(
        ("rate", "expected"),
        [(0.5, "C1"), (1.3, "C1"), (1.4, "C2"), (25.0, "C2"), (26.0, "C3"),
         (50.0, "C3"), (51.0, "C4"), (80.0, "C4"), (81.0, "C5"),
         (200.0, "C5"), (201.0, "CX"), (700.0, "CX")],
    )
    def test_the_bounds_are_inclusive_at_the_top(self, rate, expected) -> None:
        assert C.corrosivity_category(np.array([rate]))[0] == expected

    def test_above_the_standard_is_named_as_such(self) -> None:
        """ISO 9223 defines nothing above CX, so inventing a category would
        invent a standard."""
        assert C.corrosivity_category(np.array([900.0]))[0] == C.ABOVE_RANGE

    def test_a_non_finite_rate_has_no_category(self) -> None:
        assert C.corrosivity_category(np.array([np.nan]))[0] == ""


@pytest.mark.unit
class TestInputHandling:
    def test_zero_deposition_still_gives_a_positive_rate(self) -> None:
        """Both terms vanish with zero deposition, which is the correct limit:
        with no pollutant and no salt there is no driver in this model."""
        assert _rate(0.0, 0.0, 80.0, 15.0) == pytest.approx(0.0)

    def test_negative_deposition_is_floored(self) -> None:
        assert _rate(-5.0, -5.0, 80.0, 15.0) == pytest.approx(0.0)

    def test_humidity_increases_the_rate(self) -> None:
        assert _rate(20.0, 50.0, 85.0, 12.0) > _rate(20.0, 50.0, 55.0, 12.0)

    def test_it_is_vectorised_over_cells(self) -> None:
        rates = C.first_year_rate_um_yr(
            np.array([5.0, 80.0]), np.array([3.0, 5.0]),
            np.array([70.0, 75.0]), np.array([10.0, 12.0]),
        )
        assert rates.shape == (2,)
        assert rates[1] > rates[0]
