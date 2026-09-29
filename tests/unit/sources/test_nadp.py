"""Tests for the NADP gridded deposition reader.

The georeferencing is the dangerous part. A wrong CRS does not raise: it assigns
Gulf-coast chloride to Kansas and the numbers still look like deposition. So the
projection is asserted against the file's own keys, and the real grid is checked
against geography that cannot be coincidence - coastal chloride must exceed
interior chloride by more than an order of magnitude.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hazard_platform.sources import nadp

#: Conus Albers on NAD83, as the grids carry it.
GOOD_PARAMS = (29.5, 45.5, 23.0, -96.0, 0.0, 0.0, 0.0174532925199433,
               6378137.0, 298.257222101, 0.0)
GOOD_NAME = (
    "PCS Name = USA_Contiguous_Albers_Equal_Area_Conic_USGS_version|"
    "GCS Name = GCS_North_American_1983|Datum = D_North_American_1983"
)


@pytest.mark.unit
class TestGeoreferencingGuard:
    def test_the_real_projection_passes(self) -> None:
        nadp.assert_georeferencing(GOOD_PARAMS, GOOD_NAME)

    def test_a_non_albers_projection_is_refused(self) -> None:
        with pytest.raises(RuntimeError, match="not an Albers projection"):
            nadp.assert_georeferencing(GOOD_PARAMS, "PCS Name = WGS_1984_UTM_Zone_19N")

    def test_a_changed_datum_is_refused(self) -> None:
        with pytest.raises(RuntimeError, match="not on NAD83"):
            nadp.assert_georeferencing(
                GOOD_PARAMS,
                "PCS Name = USA_Contiguous_Albers_Equal_Area_Conic|"
                "GCS Name = GCS_WGS_1984|Datum = D_WGS_1984",
            )

    def test_a_shifted_central_meridian_is_refused(self) -> None:
        """The failure that would relocate every value without raising.

        Moving the central meridian from -96 to -100 shifts the whole surface
        east by hundreds of kilometres while every pixel stays a plausible
        deposition number.
        """
        shifted = (29.5, 45.5, 23.0, -100.0, 0.0, 0.0, 0.0174532925199433,
                   6378137.0, 298.257222101, 0.0)
        with pytest.raises(RuntimeError, match="central meridian"):
            nadp.assert_georeferencing(shifted, GOOD_NAME)

    def test_changed_standard_parallels_are_refused(self) -> None:
        bad = (33.0, 45.0, 23.0, -96.0, 0.0, 0.0, 0.0174532925199433,
               6378137.0, 298.257222101, 0.0)
        with pytest.raises(RuntimeError, match="standard parallel"):
            nadp.assert_georeferencing(bad, GOOD_NAME)


@pytest.mark.unit
class TestUnitConversions:
    def test_kg_per_hectare_year_to_mg_per_m2_day(self) -> None:
        """1 kg/ha is 100 mg/m2; spread over a year that is 100/365.25 a day."""
        got = nadp.chloride_mg_m2_day(np.array([1.0]))[0]
        assert got == pytest.approx(100.0 / 365.25, rel=1e-12)

    def test_sulfate_is_converted_to_an_SO2_equivalent_mass(self) -> None:
        """ISO 9223's sulfur term is SO2 deposition while NTN measures the
        sulfate ion, so the mass passes through sulfur: 1 kg of SO4 carries
        0.334 kg of S, which is 0.667 kg of SO2."""
        assert nadp.SULFATE_TO_SO2 == pytest.approx(0.6669, abs=1e-3)
        one = nadp.sulfur_dioxide_mg_m2_day(np.array([1.0]))[0]
        assert one == pytest.approx(nadp.chloride_mg_m2_day(np.array([1.0]))[0] * 0.6669,
                                    rel=1e-3)

    def test_the_conversion_is_linear_and_zero_preserving(self) -> None:
        got = nadp.chloride_mg_m2_day(np.array([0.0, 2.0, 4.0]))
        assert got[0] == 0.0
        assert got[2] == pytest.approx(2.0 * got[1])


@pytest.mark.unit
class TestSampling:
    def _grid(self) -> nadp.DepositionGrid:
        """A 2x2 grid with a known corner, one metre-ish pixels scaled up."""
        values = np.array([[1.0, 2.0], [3.0, 4.0]])
        return nadp.DepositionGrid(
            values=values, ion="Cl", year=2019,
            origin_x=-2358029.0627, origin_y=3168660.669,
            pixel_size_m=4134.354,
        )

    def test_a_point_outside_the_grid_is_nan_not_clamped(self) -> None:
        """Clamping would silently attribute an edge pixel's deposition to
        somewhere far outside the surface."""
        grid = self._grid()
        got = grid.sample_points(np.array([10.0]), np.array([-160.0]))
        assert np.isnan(got[0])

    def test_nodata_pixels_become_nan(self) -> None:
        values = np.full((2, 2), -3.4028235e38)
        grid = nadp.DepositionGrid(
            values=values, ion="Cl", year=2019,
            origin_x=-2358029.0627, origin_y=3168660.669, pixel_size_m=4134.354,
        )
        # A point inside the grid footprint still returns NaN, because the
        # surface has no value there - every ocean pixel looks like this.
        from pyproj import Transformer
        t = Transformer.from_crs(nadp.GRID_CRS, "EPSG:4326", always_xy=True)
        lon, lat = t.transform(-2358029.0 + 2000.0, 3168660.0 - 2000.0)
        assert np.isnan(grid.sample_points(np.array([lat]), np.array([lon]))[0])


@pytest.mark.unit
class TestAgainstTheRealGrid:
    """Geography that cannot be coincidence, which is what validates the CRS."""

    CACHE = Path("examples/demo_outputs/cache/validation/nadp")

    @pytest.fixture(scope="class")
    def grids(self):
        if not (self.CACHE / "nadp_Cl_dep_2019.zip").exists():
            pytest.skip("NADP grids not cached")
        return (
            nadp.fetch_deposition_grid("Cl", 2019, cache_dir=self.CACHE),
            nadp.fetch_deposition_grid("SO4", 2019, cache_dir=self.CACHE),
        )

    def test_coastal_chloride_dwarfs_interior_chloride(self, grids) -> None:
        """Sea salt is the chloride source, so this ratio is large and its
        absence would mean the surface is misplaced."""
        chloride, _sulfate = grids
        coastal = nadp.chloride_mg_m2_day(chloride.sample_points(
            np.array([29.30, 35.25, 41.49]), np.array([-94.80, -75.53, -71.31]),
        ))
        interior = nadp.chloride_mg_m2_day(chloride.sample_points(
            np.array([37.75, 39.74]), np.array([-99.97, -104.99]),
        ))
        assert np.nanmean(coastal) / np.nanmean(interior) > 10.0

    def test_sulfate_peaks_in_the_ohio_valley_not_the_arid_west(self, grids) -> None:
        _chloride, sulfate = grids
        valley = nadp.sulfur_dioxide_mg_m2_day(sulfate.sample_points(
            np.array([39.96, 38.35]), np.array([-83.00, -81.63]),
        ))
        west = nadp.sulfur_dioxide_mg_m2_day(sulfate.sample_points(
            np.array([39.53]), np.array([-119.81]),
        ))
        assert np.nanmean(valley) > 3.0 * np.nanmean(west)

    def test_the_ocean_has_no_value(self, grids) -> None:
        """The kriged surface covers land; a number in the mid-Atlantic would
        mean the grid is offset."""
        chloride, _ = grids
        got = chloride.sample_points(np.array([36.0]), np.array([-70.0]))
        assert np.isnan(got[0])

    def test_wet_only_deposition_lands_in_ISOs_lowest_bands(self, grids) -> None:
        """The limitation this reader documents, asserted so it is not forgotten.

        NTN measures WET deposition. Sea salt and SO2 arrive largely dry, so
        even the wettest coastal chloride here is an order of magnitude below
        ISO 9223's severe-marine deposition rates, and these values are a floor
        rather than an estimate.
        """
        chloride, _ = grids
        peak = np.nanmax(nadp.chloride_mg_m2_day(chloride.values[
            chloride.values > nadp.NODATA_BELOW
        ]))
        assert peak < 60.0, (
            f"wet-only chloride peaked at {peak:.1f} mg/m2/day; ISO's S2 band "
            f"tops out at 60 and severe marine reaches 300+"
        )
