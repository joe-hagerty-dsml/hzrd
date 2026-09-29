"""Tests for the Jones freezing-rain accretion model.

Expected values come from the published model, not from this implementation's
output. The closed form is available whenever wind is zero, which anchors the
whole thing: a calm event of depth P gives P / (pi * 0.9) mm of radial glaze.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from hazard_platform.foundation.accretion import kernels as A


@pytest.mark.unit
class TestEquivalentRadialIce:
    def test_the_calm_case_matches_the_closed_form(self) -> None:
        """With no wind the model collapses to depth / (pi * rho_i)."""
        got = A.equivalent_radial_ice_mm(np.array([25.0]), np.array([0.0]))
        assert got[0] == pytest.approx(25.0 / (math.pi * 0.9), rel=1e-9)

    def test_the_calm_case_is_independent_of_duration(self) -> None:
        """The wind term is the only non-linear one, so calm accretion depends
        on the total depth alone - and that invariant is what makes the
        unknown-duration problem bounded rather than fatal."""
        depths = np.array([25.0])
        calm = np.array([0.0])
        reference = A.equivalent_radial_ice_mm(depths, calm, hours=12.0)[0]
        for hours in (1.0, 4.0, 24.0, 48.0):
            assert A.equivalent_radial_ice_mm(depths, calm, hours=hours)[0] == (
                pytest.approx(reference, rel=1e-12)
            )

    def test_a_LONGER_event_accretes_MORE_for_a_fixed_depth(self) -> None:
        """Counterintuitive, and a property of the standard model, not a bug.

        Liquid water content goes as P^0.846 - sublinear - so the horizontal
        flux integrates to hours^0.154: a gentler, longer event sweeps more
        total droplet mass past the conductor than a downpour of equal depth.
        Anyone "correcting" this to the intuitive direction breaks the model.
        """
        depth, wind = np.array([25.0]), np.array([10.0])
        results = [
            A.equivalent_radial_ice_mm(depth, wind, hours=h)[0]
            for h in (1.0, 2.0, 4.0, 8.0, 12.0, 24.0)
        ]
        assert results == sorted(results), f"not monotonic in duration: {results}"
        assert results[-1] / results[0] < 2.0, (
            "the duration sensitivity should be bounded, about 1.5x across 1-24 h"
        )

    def test_wind_increases_accretion(self) -> None:
        depth = np.array([10.0])
        calm = A.equivalent_radial_ice_mm(depth, np.array([0.0]))[0]
        windy = A.equivalent_radial_ice_mm(depth, np.array([15.0]))[0]
        assert windy > calm

    def test_no_precipitation_gives_no_ice_however_windy(self) -> None:
        got = A.equivalent_radial_ice_mm(np.array([0.0]), np.array([30.0]))
        assert got[0] == 0.0

    def test_negative_inputs_are_floored_not_propagated(self) -> None:
        got = A.equivalent_radial_ice_mm(np.array([-5.0]), np.array([-2.0]))
        assert got[0] == 0.0

    def test_a_non_positive_duration_is_refused(self) -> None:
        with pytest.raises(ValueError, match="hours must be positive"):
            A.equivalent_radial_ice_mm(np.array([1.0]), np.array([1.0]), hours=0.0)


@pytest.mark.unit
class TestLiquidWaterContent:
    def test_it_is_sublinear_in_rate(self) -> None:
        """The exponent is 0.846: doubling the rate less than doubles the LWC,
        which is the whole reason duration matters the way it does."""
        single = A.liquid_water_content_g_m3(np.array([2.0]))[0]
        double = A.liquid_water_content_g_m3(np.array([4.0]))[0]
        assert double < 2.0 * single

    def test_zero_rate_is_zero(self) -> None:
        assert A.liquid_water_content_g_m3(np.array([0.0]))[0] == 0.0


@pytest.mark.unit
class TestIceLoad:
    def test_a_known_design_case(self) -> None:
        """25 mm radial glaze on a 28 mm conductor is about 3.7 kg/m, the severe
        end of ASCE 74's ice loading."""
        got = A.ice_load_kg_m(np.array([25.0]), 28.0)
        assert got[0] == pytest.approx(3.746, abs=0.01)

    def test_the_same_radial_ice_is_heavier_on_a_fatter_conductor(self) -> None:
        """The annulus area is pi*R*(D+R), so the load is not a property of the
        ice thickness alone - it scales with what the ice formed on."""
        thin = A.ice_load_kg_m(np.array([25.0]), 28.0)[0]
        fat = A.ice_load_kg_m(np.array([25.0]), 40.0)[0]
        assert fat > thin

    def test_the_annulus_geometry_is_not_linear_in_thickness(self) -> None:
        """Doubling radial thickness more than doubles the load."""
        single = A.ice_load_kg_m(np.array([10.0]), 28.0)[0]
        double = A.ice_load_kg_m(np.array([20.0]), 28.0)[0]
        assert double > 2.0 * single

    def test_zero_ice_is_zero_load(self) -> None:
        assert A.ice_load_kg_m(np.array([0.0]), 28.0)[0] == 0.0


@pytest.mark.unit
class TestAccumulation:
    def test_a_deposit_persists_below_freezing(self) -> None:
        got = A.accumulate_radial_ice_mm(
            np.array([10.0, 0.0, 0.0]), np.array([-5.0, -5.0, -5.0]),
        )
        assert list(got) == [10.0, 10.0, 10.0]

    def test_a_deposit_melts_above_freezing(self) -> None:
        got = A.accumulate_radial_ice_mm(
            np.array([10.0, 0.0, 0.0, 0.0]), np.array([-5.0, 2.0, 2.0, 10.0]),
        )
        assert got[0] == pytest.approx(10.0)
        assert got[1] == pytest.approx(7.0)      # 10 - 1.5*2
        assert got[2] == pytest.approx(4.0)
        assert got[3] == pytest.approx(0.0)      # floored, not negative

    def test_accumulation_never_goes_negative(self) -> None:
        got = A.accumulate_radial_ice_mm(np.array([1.0, 0.0]), np.array([0.0, 40.0]))
        assert (got >= 0.0).all()

    def test_successive_events_add(self) -> None:
        got = A.accumulate_radial_ice_mm(
            np.array([5.0, 5.0]), np.array([-5.0, -5.0]),
        )
        assert got[1] == pytest.approx(10.0)

    def test_a_panel_accumulates_per_cell(self) -> None:
        """An (n_cells, n_days) panel must run each cell's own series; pooling
        would let one cell's deposit appear on another."""
        increments = np.array([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0]])
        got = A.accumulate_radial_ice_mm(increments, np.full((2, 3), -2.0))
        assert got.tolist() == [[5.0, 5.0, 5.0], [0.0, 5.0, 5.0]]

    def test_mismatched_shapes_are_refused(self) -> None:
        with pytest.raises(ValueError, match="shape mismatch"):
            A.accumulate_radial_ice_mm(np.array([1.0, 2.0]), np.array([0.0]))
