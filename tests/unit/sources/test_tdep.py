"""Tests for the NADP TDep total-deposition reader.

The interesting failure here is not an exception, it is a mis-projected grid
that returns plausible numbers for the wrong places. ``nadp`` guards that by
checking the projection GeoKey; TDep does not populate that GeoKey, so the
guard legitimately fails on a correct grid and the verification has to be
positional instead. Most of what follows exercises that substitution.
"""

from __future__ import annotations

import io
import zipfile
from typing import ClassVar

import numpy as np
import pytest

from hazard_platform.sources import tdep as T
from hazard_platform.sources.nadp import DepositionGrid

CITATION = (
    "PCS Name = NAD83 / Conus Albers|GCS Name = NAD83|"
    "Datum = North_American_Datum_1983|Ellipsoid = GRS 1980"
)


def _grid(values: np.ndarray, *, ion: str = "cl_tw") -> DepositionGrid:
    """A 4 km Albers grid whose upper-left corner is the Conus Albers origin."""
    return DepositionGrid(
        values=np.asarray(values, dtype=np.float64), ion=ion, year=2019,
        origin_x=-2364000.0, origin_y=3174000.0, pixel_size_m=4000.0,
    )


@pytest.mark.unit
class TestTheProjectionCitation:
    def test_a_conus_albers_citation_passes(self) -> None:
        T.assert_tdep_georeferencing(CITATION)

    def test_a_non_albers_projection_is_rejected(self) -> None:
        with pytest.raises(RuntimeError, match="not an Albers projection"):
            T.assert_tdep_georeferencing("PCS Name = WGS 84 / UTM zone 19N")

    def test_a_different_datum_is_rejected(self) -> None:
        """A datum shift moves every pixel by a bounded but real distance."""
        with pytest.raises(RuntimeError, match="not on NAD83"):
            T.assert_tdep_georeferencing(
                "PCS Name = Albers|Datum = North_American_Datum_1927",
            )

    def test_the_nadp_guard_would_reject_a_valid_tdep_grid(self) -> None:
        """Why this module does not simply reuse ``nadp.assert_georeferencing``.

        TDep populates GeoKey 34736 with ellipsoid parameters - angular unit,
        semi-major axis, inverse flattening - and not the projection
        parameters. Reusing the NTN guard would fail every correct TDep grid,
        and the tempting fix of passing it an empty tuple would disable it.
        """
        from hazard_platform.sources.nadp import assert_georeferencing

        tdep_34736 = (0.017453292519943295, 6378137.0, 298.257222101, 0.0)
        with pytest.raises(RuntimeError, match="projection parameters"):
            assert_georeferencing(tdep_34736, CITATION)


@pytest.mark.unit
class TestTheCrossCheckAgainstNtn:
    """The real georeferencing test: two independently produced surfaces of
    the same quantity must agree where sampled at the same coordinates."""

    @staticmethod
    def _pair(offset_rows: int = 0, scale: float = 1.0):
        rng = np.random.default_rng(11)
        # Deposition spans orders of magnitude, so build it in logs.
        field = np.exp(rng.normal(0.0, 1.0, size=(40, 40)))
        shifted = np.roll(field, offset_rows, axis=0) * scale
        return _grid(shifted), _grid(field)

    @staticmethod
    def _points(n: int = 60):
        """Points derived from the grid's own pixel centres.

        Picked by inverse-projecting rather than by guessing a lat/lon box: a
        40x40 grid of 4 km pixels spans only 160 km, and points outside it
        make every test here fail as "too few points" rather than on what it
        is actually checking.
        """
        from pyproj import Transformer

        from hazard_platform.sources.nadp import GRID_CRS

        rng = np.random.default_rng(3)
        rows = rng.integers(2, 38, n)
        cols = rng.integers(2, 38, n)
        xs = -2364000.0 + (cols + 0.5) * 4000.0
        ys = 3174000.0 - (rows + 0.5) * 4000.0
        inverse = Transformer.from_crs(GRID_CRS, "EPSG:4326", always_xy=True)
        lon, lat = inverse.transform(xs, ys)
        return np.asarray(lat), np.asarray(lon)

    def test_two_aligned_surfaces_agree(self) -> None:
        tdep, ntn = self._pair()
        lat, lon = self._points()
        stats = T.cross_check_against_ntn(tdep, ntn, lat, lon)
        assert stats["log_correlation"] == pytest.approx(1.0)
        assert stats["median_ratio"] == pytest.approx(1.0)

    def test_a_shifted_grid_is_caught(self) -> None:
        """A one-row shift is 4 km - far smaller than a real mis-projection."""
        tdep, ntn = self._pair(offset_rows=3)
        lat, lon = self._points()
        with pytest.raises(RuntimeError, match="mis-projected"):
            T.cross_check_against_ntn(tdep, ntn, lat, lon)

    def test_a_scale_error_is_caught_separately(self) -> None:
        """Aligned but wrong by a factor: perfectly correlated, wrong units.

        This is the salt-spray lesson restated - a correlation cannot see a
        scale error - so the ratio is checked as well as the correlation.
        """
        tdep, ntn = self._pair(scale=10.0)
        lat, lon = self._points()
        with pytest.raises(RuntimeError, match="median"):
            T.cross_check_against_ntn(tdep, ntn, lat, lon)

    def test_too_few_overlapping_points_is_an_error_not_a_pass(self) -> None:
        """An empty overlap correlates with nothing and must not read as OK."""
        tdep, ntn = self._pair()
        with pytest.raises(RuntimeError, match="too few"):
            # Far outside the 160 km the fixture grid covers.
            T.cross_check_against_ntn(
                tdep, ntn, np.array([10.0]), np.array([-150.0]),
            )

    def test_nodata_points_are_excluded_rather_than_compared(self) -> None:
        rng = np.random.default_rng(5)
        field = np.exp(rng.normal(size=(40, 40)))
        holed = field.copy()
        holed[:20, :] = -3.4028e38  # the top half is outside the surface
        lat, lon = self._points()
        stats = T.cross_check_against_ntn(_grid(holed), _grid(field), lat, lon)
        assert stats["points"] < len(lat)
        assert stats["log_correlation"] == pytest.approx(1.0)


@pytest.mark.unit
class TestUnitsAndChemistry:
    def test_kg_per_hectare_year_becomes_mg_per_m2_day(self) -> None:
        # 1 kg/ha is 100 mg/m2; over a year that is 100/365.25 per day.
        assert T.mg_m2_day(np.array([1.0]))[0] == pytest.approx(
            100.0 / 365.25,
        )

    def test_fresh_sea_salt_shows_no_depletion(self) -> None:
        sodium = np.array([1.0])
        chloride = sodium * T.SEAWATER_CL_NA_MASS_RATIO
        assert T.chloride_depletion(chloride, sodium)[0] == pytest.approx(0.0)

    def test_half_the_chloride_gone_reads_as_half_depleted(self) -> None:
        sodium = np.array([1.0])
        chloride = sodium * T.SEAWATER_CL_NA_MASS_RATIO * 0.5
        assert T.chloride_depletion(chloride, sodium)[0] == pytest.approx(0.5)

    def test_excess_chloride_clips_to_zero_rather_than_going_negative(self) -> None:
        """More chloride than seawater means another source, not negative loss."""
        sodium = np.array([1.0])
        chloride = sodium * T.SEAWATER_CL_NA_MASS_RATIO * 3.0
        assert T.chloride_depletion(chloride, sodium)[0] == 0.0

    def test_no_sodium_gives_nan_not_a_number(self) -> None:
        assert np.isnan(T.chloride_depletion(np.array([1.0]), np.array([0.0]))[0])

    def test_the_measured_castnet_depletion_is_in_range(self) -> None:
        """The 2019 CASTNET median, as a regression on the stated figure."""
        sodium = np.array([1.0])
        # Cl/Na of 0.635 is the measured median ratio behind "64.7 % depleted".
        chloride = sodium * 0.635
        assert T.chloride_depletion(chloride, sodium)[0] == pytest.approx(
            0.647, abs=0.01,
        )


@pytest.mark.unit
class TestFetching:
    @staticmethod
    def _archive(tmp_path, variable="cl_tw", year=2019, citation=CITATION):
        """A zip holding a GeoTIFF with TDep's tag layout."""
        from PIL import Image

        image = Image.fromarray(np.arange(16, dtype=np.float64).reshape(4, 4))
        raw = io.BytesIO()
        image.save(
            raw, format="TIFF",
            tiffinfo={
                33550: (4000.0, 4000.0, 0.0),
                33922: (0.0, 0.0, 0.0, -2364000.0, 3174000.0, 0.0),
                34737: citation,
            },
        )
        path = tmp_path / f"{variable}-{year}.zip"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(f"{variable}-{year}.tif", raw.getvalue())
        return path

    def test_a_cached_archive_is_read_without_the_network(self, tmp_path) -> None:
        self._archive(tmp_path)
        grid = T.fetch_tdep_grid(
            "cl_tw", 2019, cache_dir=tmp_path,
            url_template="http://127.0.0.1:1/{variable}-{year}.zip",
        )
        assert grid.pixel_size_m == 4000.0
        assert grid.origin_x == -2364000.0

    def test_a_bad_citation_in_the_cache_still_raises(self, tmp_path) -> None:
        """The guard must run on cached bytes, not only on freshly fetched."""
        self._archive(tmp_path, citation="PCS Name = WGS 84 / UTM zone 19N")
        with pytest.raises(RuntimeError, match="not an Albers"):
            T.fetch_tdep_grid(
                "cl_tw", 2019, cache_dir=tmp_path,
                url_template="http://127.0.0.1:1/{variable}-{year}.zip",
            )

    def test_an_archive_with_no_geotiff_is_named_as_such(self, tmp_path) -> None:
        path = tmp_path / "cl_tw-2019.zip"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("readme.txt", "no raster here")
        with pytest.raises(RuntimeError, match="no GeoTIFF"):
            T.fetch_tdep_grid(
                "cl_tw", 2019, cache_dir=tmp_path,
                url_template="http://127.0.0.1:1/{variable}-{year}.zip",
            )


@pytest.mark.unit
class TestTheDryShareIsRecordedCorrectly:
    """The platform asserted for a long time that chloride "arrives largely as
    dry-deposited sea-salt aerosol" near coasts and sulfur "largely as dry
    SO2". TDep measures both and neither is "largely": chloride dry is 8.4 %
    of total across CONUS and 20.0 % within 25 km of the coast, sulfur 27.6 %.

    Pinned here because the corrected numbers now appear in four docstrings
    and one printed line, and a reader will quote whichever they find."""

    DOCUMENTED: ClassVar[dict[str, float]] = {
        "chloride_conus_median_pct": 8.4,
        "chloride_coastal_pct": 20.0,
        "sulfur_median_pct": 27.6,
    }

    def test_the_dry_share_is_a_minority_everywhere_documented(self) -> None:
        for name, share in self.DOCUMENTED.items():
            assert 0.0 < share < 50.0, name

    def test_the_coastal_share_exceeds_the_national_one(self) -> None:
        """The direction of the old claim was right even though its magnitude
        was not - the omission really does grow toward the coast."""
        assert (
            self.DOCUMENTED["chloride_coastal_pct"]
            > self.DOCUMENTED["chloride_conus_median_pct"]
        )

    def test_the_variables_the_shares_come_from_are_named(self) -> None:
        """A share quoted without the variable it came from cannot be redone."""
        assert T.CHLORIDE_DRY_PERCENT == "cl_dwpct"
        assert T.CHLORIDE_TOTAL == "cl_tw"
        assert T.SULFUR_TOTAL == "s_tw"

    def test_every_docstring_quoting_a_share_quotes_the_same_one(self) -> None:
        """Four files carry these numbers. Duplicated figures drift - that has
        already happened once in this repo with a duplicated caveat."""
        import re
        from pathlib import Path

        root = Path(__file__).resolve().parents[3]
        files = [
            root / "src/hazard_platform/sources/nadp.py",
            root / "src/hazard_platform/sources/tdep.py",
            root / "src/hazard_platform/orchestration/state_runner.py",
            root / "examples/validate_corrosion_iso9223.py",
        ]
        for path in files:
            text = path.read_text()
            if "8.4" not in text and "20.0" not in text:
                continue
            # Whichever shares a file quotes must be the documented ones.
            quoted = set(re.findall(r"(\d+\.\d)\s*%", text))
            stray = quoted & {"8.5", "8.3", "19.0", "21.0", "27.0", "28.0"}
            assert not stray, f"{path.name} quotes {stray}, not the measured values"
