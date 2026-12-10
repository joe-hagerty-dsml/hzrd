"""Unit tests for foundation/terrain/kernels.py."""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.terrain import kernels


@pytest.mark.unit
class TestCoastalExposure:
    def test_zero_distance_maps_to_one(self) -> None:
        d = np.array([0.0])
        assert kernels.coastal_exposure(d, lam_per_km=0.05)[0] == pytest.approx(1.0)

    def test_monotonically_decreasing(self) -> None:
        d = np.array([0.0, 5.0, 20.0, 100.0])
        exp = kernels.coastal_exposure(d, lam_per_km=0.05)
        assert np.all(np.diff(exp) < 0)

    def test_negative_distance_clipped(self) -> None:
        d = np.array([-1.0])
        assert kernels.coastal_exposure(d, lam_per_km=0.05)[0] == pytest.approx(1.0)

    def test_bounded_0_1(self) -> None:
        d = np.linspace(0, 1000, 50)
        exp = kernels.coastal_exposure(d, lam_per_km=0.05)
        assert np.all(exp >= 0.0)
        assert np.all(exp <= 1.0)


@pytest.mark.unit
class TestWindShelter:
    def test_complement_of_exposure(self) -> None:
        exp = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        shel = kernels.wind_shelter(exp)
        assert np.allclose(shel, 1.0 - exp)

    def test_clipping_on_out_of_range_input(self) -> None:
        # Out-of-range inputs (shouldn't happen in production) still clip cleanly.
        exp = np.array([-0.1, 1.5])
        shel = kernels.wind_shelter(exp)
        assert shel[0] == pytest.approx(1.0)
        assert shel[1] == pytest.approx(0.0)


@pytest.mark.unit
class TestRoughnessLength:
    def test_known_nlcd_codes(self) -> None:
        table = {11: 0.001, 41: 1.0, 82: 0.1}
        nlcd = np.array([11, 41, 82])
        z0 = kernels.roughness_length(nlcd, table=table, default=0.2)
        assert z0[0] == pytest.approx(0.001)
        assert z0[1] == pytest.approx(1.0)
        assert z0[2] == pytest.approx(0.1)

    def test_missing_code_returns_default(self) -> None:
        z0 = kernels.roughness_length(np.array([999]), table={}, default=0.07)
        assert z0[0] == pytest.approx(0.07)

    def test_string_input_coerced(self) -> None:
        # Silver layer often stores NLCD as string or numeric mixed types.
        z0 = kernels.roughness_length(np.array(["11"]), table={11: 0.001}, default=1.0)
        assert z0[0] == pytest.approx(0.001)


@pytest.mark.unit
class TestTopographicWetnessIndex:
    def test_flat_slope_uses_epsilon_floor(self) -> None:
        fa = np.array([10.0])
        slope = np.array([0.0])  # tan(0) = 0, so denom = epsilon
        twi = kernels.topographic_wetness_index(fa, slope, epsilon=1e-3)
        assert twi[0] == pytest.approx(np.log(10.0 / 1e-3))

    def test_steeper_slope_lower_twi(self) -> None:
        fa = np.array([10.0, 10.0, 10.0])
        slope = np.array([1.0, 5.0, 20.0])
        twi = kernels.topographic_wetness_index(fa, slope, epsilon=1e-3)
        assert twi[0] > twi[1] > twi[2]

    def test_more_flow_higher_twi(self) -> None:
        fa = np.array([1.0, 10.0, 100.0])
        slope = np.array([5.0, 5.0, 5.0])
        twi = kernels.topographic_wetness_index(fa, slope, epsilon=1e-3)
        assert twi[0] < twi[1] < twi[2]


@pytest.mark.unit
class TestSolarExposure:
    def test_south_facing_beats_north_facing_in_nh(self) -> None:
        slope = np.array([30.0, 30.0])
        aspect = np.array([180.0, 0.0])  # south, north
        lat = np.array([41.5, 41.5])
        solar = kernels.solar_exposure(slope, aspect, lat)
        assert solar[0] > solar[1]

    def test_flat_cells_have_intermediate_exposure(self) -> None:
        slope = np.array([0.0])
        aspect = np.array([180.0])
        lat = np.array([41.5])
        solar = kernels.solar_exposure(slope, aspect, lat)
        assert 0.0 <= solar[0] <= 1.0

    def test_southern_hemisphere_flips_preference(self) -> None:
        slope = np.array([30.0, 30.0])
        aspect = np.array([180.0, 0.0])
        lat = np.array([-30.0, -30.0])
        solar = kernels.solar_exposure(slope, aspect, lat)
        # North-facing (aspect=0) should now beat south-facing (aspect=180) in SH.
        assert solar[1] > solar[0]

    def test_output_bounded(self) -> None:
        rng = np.random.default_rng(0)
        n = 200
        slope = rng.uniform(0, 60, n)
        aspect = rng.uniform(0, 360, n)
        lat = rng.uniform(-60, 60, n)
        solar = kernels.solar_exposure(slope, aspect, lat)
        assert np.all(solar >= 0.0)
        assert np.all(solar <= 1.0)


@pytest.mark.unit
class TestWindExposure:
    @pytest.fixture
    def cover_table(self) -> dict[int, float]:
        return {11: 1.0, 41: 0.2, 71: 0.9}

    def test_output_bounded(self, cover_table: dict[int, float]) -> None:
        n = 50
        rng = np.random.default_rng(0)
        slope = rng.uniform(0, 60, n)
        aspect = rng.uniform(0, 360, n)
        nlcd = rng.choice(list(cover_table.keys()), n)
        coastal = rng.uniform(0, 1, n)
        exp = kernels.wind_exposure(
            slope,
            aspect,
            nlcd,
            coastal,
            nlcd_cover_exposure=cover_table,
            default_cover_exposure=0.5,
            prevailing_wind_direction_deg=270.0,
            w_slope=0.3,
            w_aspect=0.2,
            w_cover=0.3,
            w_coastal=0.2,
        )
        assert np.all(exp >= 0.0)
        assert np.all(exp <= 1.0)

    def test_forest_shelters_more_than_water(self, cover_table: dict[int, float]) -> None:
        # Hold other factors constant; land-cover alone should move the result.
        slope = np.array([10.0, 10.0])
        aspect = np.array([270.0, 270.0])
        coastal = np.array([0.5, 0.5])
        nlcd = np.array([41, 11])  # forest, water
        exp = kernels.wind_exposure(
            slope,
            aspect,
            nlcd,
            coastal,
            nlcd_cover_exposure=cover_table,
            default_cover_exposure=0.5,
            prevailing_wind_direction_deg=270.0,
            w_slope=0.3,
            w_aspect=0.2,
            w_cover=0.3,
            w_coastal=0.2,
        )
        assert exp[0] < exp[1]


@pytest.mark.unit
class TestReliefPosition:
    def test_bounded_minus1_plus1(self) -> None:
        elev = np.array([-10_000.0, 10_000.0, 100.0, 0.0])
        rp = kernels.relief_position(elev, reference_elevation=50.0, half_range_m=100.0)
        assert np.all(rp >= -1.0)
        assert np.all(rp <= 1.0)

    def test_reference_elevation_gives_zero(self) -> None:
        elev = np.array([50.0])
        rp = kernels.relief_position(elev, reference_elevation=50.0, half_range_m=100.0)
        assert rp[0] == pytest.approx(0.0)

    def test_rejects_non_positive_range(self) -> None:
        with pytest.raises(ValueError):
            kernels.relief_position(np.array([1.0]), 0.0, half_range_m=0.0)


@pytest.mark.unit
class TestLandWaterAndOpenWater:
    def test_land_water_class_categorization(self) -> None:
        nlcd = np.array([11, 12, 90, 95, 41, 82, 999])
        cls = kernels.land_water_class_from_nlcd(nlcd)
        assert list(cls) == ["water", "ice", "wetland", "wetland", "land", "land", "land"]

    def test_open_water_fraction_binary(self) -> None:
        nlcd = np.array([11, 41, 90, 11])
        frac = kernels.open_water_fraction_from_nlcd(nlcd)
        assert list(frac) == [1.0, 0.0, 0.0, 1.0]


@pytest.mark.unit
class TestUpwindOpenWater:
    """The water UPWIND of a cell, which is not the water inside it.

    ``source_strength`` multiplies by open water as a NECESSARY factor,
    and it was being handed the NLCD class-11 share of the hexagon. A
    cell with no pond in it therefore generated no sea salt whatever -
    44 of 60 real Rhode Island cells, at measured ocean distances of
    0.53 to 1.42 km, with every downstream column exactly zero.
    """

    def test_a_dry_cell_near_the_ocean_still_has_water_upwind(self) -> None:
        """The defect, stated as a test: zero pond, 1 km from the sea."""
        out = kernels.upwind_open_water_fraction(
            np.array([1.0]), np.array([0.0]),
        )
        assert out[0] == pytest.approx(1.0)

    def test_a_cell_that_is_water_keeps_its_local_source(self) -> None:
        """The within-cell fraction is a FLOOR, not a veto."""
        out = kernels.upwind_open_water_fraction(
            np.array([np.nan]), np.array([0.6]),
        )
        assert out[0] == pytest.approx(0.6)

    def test_no_coast_and_no_local_water_is_zero(self) -> None:
        """A genuinely non-marine cell must still read zero."""
        out = kernels.upwind_open_water_fraction(
            np.array([np.nan]), np.array([0.0]),
        )
        assert out[0] == pytest.approx(0.0)

    def test_it_carries_no_distance_dependence(self) -> None:
        """The inland attenuation is ``airborne_concentration``'s job.

        If this term decayed with distance too, the model would apply
        ``exp(-d / L)`` twice.
        """
        near = kernels.upwind_open_water_fraction(np.array([0.5]))
        far = kernels.upwind_open_water_fraction(np.array([500.0]))
        assert near[0] == pytest.approx(far[0])

    def test_the_result_is_bounded(self) -> None:
        out = kernels.upwind_open_water_fraction(
            np.array([1.0, np.nan]), np.array([5.0, -2.0]),
        )
        assert out.min() >= 0.0
        assert out.max() <= 1.0

    def test_it_is_not_the_within_cell_kernel(self) -> None:
        """Two different quantities, and conflating them was the defect."""
        within = kernels.open_water_fraction_from_nlcd(np.array([42]))
        upwind = kernels.upwind_open_water_fraction(np.array([1.0]), within)
        assert within[0] == pytest.approx(0.0)
        assert upwind[0] == pytest.approx(1.0)
