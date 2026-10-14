"""Tests for the HURDAT2 tropical cyclone best-track reader.

Every interesting failure here is silent. A knots-to-m/s factor applied twice,
a dropped hemisphere sign, a nautical mile read as a kilometre - each leaves a
finite, plausible wind field in the wrong place or at the wrong scale, and this
platform has already shipped exactly that class of error once (salt spray ran
2,427x low while still correlating at +0.62). So most of what follows pins
units, signs and sentinels rather than control flow.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.sources import hurdat2 as H

#: Fixtures hold the EXACT bytes of archive rows, wrapped across source lines
#: by string concatenation so the content is unchanged while the source stays
#: inside the line limit. The parser splits on commas and strips, so the column
#: padding is cosmetic - but it is preserved anyway, because a fixture that has
#: been tidied is no longer the input the reader meets.
_RADII = (
    "  200,  180,  125,  180,  120,  120,   75,  120,"
    "   90,   90,   50,   90, -999"
)
_ZEROS = (
    "    0,    0,    0,    0,    0,    0,    0,    0,"
    "    0,    0,    0,    0, -999"
)

#: Two fixes of Katrina: its 150 kt peak, and its 1100Z Louisiana landfall.
KATRINA = (
    "AL122005,            KATRINA,      2,\n"
    "20050828, 1800,  , HU, 26.3N,  88.6W, 150,  902," + _RADII + "\n"
    "20050829, 1100, L, HU, 29.3N,  89.6W, 110,  923,"
    "  200,  200,  150,  180,  120,  120,   75,  120,"
    "   90,   90,   50,   90, -999\n"
)

#: A pre-radii storm: the quadrant columns are present and zero.
OLD_STORM = (
    "AL011950,            UNNAMED,      1,\n"
    "19500812, 0600,  , HU,  25.0N,  80.0W,  70, -999," + _ZEROS + "\n"
)

#: A pre-1971 fix that tracked east past the prime meridian, in the 0-360
#: degrees-WEST convention HURDAT2 uses for those records.
WRAPPED = (
    "AL121967,              CHLOE,      1,\n"
    "19670921, 1800,  , EX, 46.0N, 358.5W,  40, -999," + _ZEROS + "\n"
)


def _load(text: str, tmp_path, **kwargs) -> pd.DataFrame:
    """Parse a literal HURDAT2 payload through the cache path."""
    (tmp_path / "hurdat2_atlantic.txt").write_text(text)
    return H.fetch_tracks(
        cache_dir=tmp_path, url="http://127.0.0.1:1/never", **kwargs,
    )


@pytest.mark.unit
class TestCoordinateParsing:
    def test_north_and_west_take_their_signs(self) -> None:
        assert H._parse_coordinate("26.3N") == pytest.approx(26.3)
        assert H._parse_coordinate("88.6W") == pytest.approx(-88.6)

    def test_south_and_east_too(self) -> None:
        assert H._parse_coordinate("12.5S") == pytest.approx(-12.5)
        assert H._parse_coordinate("3.0E") == pytest.approx(3.0)

    def test_a_dropped_sign_would_be_the_wrong_ocean(self) -> None:
        """Pinning the consequence, not just the value: 88.6 without the sign
        is in the Indian Ocean and still yields finite distances."""
        assert H._parse_coordinate("88.6W") < 0.0

    def test_the_pre_1971_wrap_is_applied(self) -> None:
        """``358.5W`` means 1.5 E, not two thirds of the way round the world."""
        assert H._parse_coordinate("358.5W") == pytest.approx(1.5)

    def test_an_in_range_value_is_returned_untouched(self) -> None:
        """The wrap must not perturb the 54,749 correct fixes by round-off -
        a fix that touches what is already right is worse than one that does
        not."""
        for text in ("54.6W", "0.0N", "180.0W", "26.3N"):
            value = H._parse_coordinate(text)
            assert value == float(text[:-1]) * (
                -1.0 if text[-1] in "WS" else 1.0
            )

    def test_an_unknown_hemisphere_raises(self) -> None:
        with pytest.raises(ValueError, match="hemisphere"):
            H._parse_coordinate("26.3X")

    def test_blank_is_nan_not_zero(self) -> None:
        """Zero is the equator and the prime meridian, both real places."""
        assert np.isnan(H._parse_coordinate("   "))


@pytest.mark.unit
class TestUnits:
    def test_knots_become_metres_per_second(self, tmp_path) -> None:
        tracks = _load(KATRINA, tmp_path)
        peak = tracks[tracks["max_wind_kt"] == 150.0].iloc[0]
        # 150 kt is 77.17 m/s. A factor applied twice gives 39.7, a factor
        # inverted gives 291 - both plausible-looking wind speeds.
        assert peak["max_wind_mps"] == pytest.approx(77.17, abs=0.02)

    def test_the_knot_factor_is_exact_by_definition(self) -> None:
        assert H.KNOTS_TO_MPS == pytest.approx(0.5144444, abs=1e-6)

    def test_nautical_miles_become_kilometres(self, tmp_path) -> None:
        tracks = _load(KATRINA, tmp_path)
        # 200 nm is 370.4 km.
        assert tracks["r34_NE_km"].iloc[0] == pytest.approx(370.4, abs=0.1)

    def test_pressure_stays_in_millibars(self, tmp_path) -> None:
        tracks = _load(KATRINA, tmp_path)
        assert tracks["min_pressure_mb"].min() == pytest.approx(902.0)


@pytest.mark.unit
class TestSentinelsAndMissingData:
    def test_a_missing_pressure_is_nan_not_minus_999(self, tmp_path) -> None:
        tracks = _load(OLD_STORM, tmp_path)
        assert np.isnan(tracks["min_pressure_mb"].iloc[0])

    def test_a_missing_radius_of_max_wind_is_nan(self, tmp_path) -> None:
        tracks = _load(KATRINA, tmp_path)
        assert tracks["radius_max_wind_km"].isna().all()

    def test_pre_2004_zero_radii_are_nan_not_zero(self, tmp_path) -> None:
        """A literal 0 before 2004 is absence of MEASUREMENT. Reading it as
        zero extent says those storms had no damaging wind field at all."""
        tracks = _load(OLD_STORM, tmp_path)
        assert not bool(tracks["radii_measured"].iloc[0])
        for quadrant in H.QUADRANTS:
            assert np.isnan(tracks[f"r34_{quadrant}_km"].iloc[0])

    def test_modern_radii_are_flagged_measured(self, tmp_path) -> None:
        tracks = _load(KATRINA, tmp_path)
        assert bool(tracks["radii_measured"].iloc[0])

    def test_an_implausible_wind_is_dropped(self) -> None:
        assert np.isnan(H._clean(500.0, low=0.0, high=H.MAX_PLAUSIBLE_WIND_KT))

    def test_bounds_are_two_sided(self) -> None:
        """Three of four defects in the DEM reader were "the bad value was a
        different kind of bad than the test anticipated"."""
        assert np.isnan(H._clean(-5.0, low=0.0, high=100.0))
        assert np.isnan(H._clean(105.0, low=0.0, high=100.0))
        assert H._clean(50.0, low=0.0, high=100.0) == 50.0


@pytest.mark.unit
class TestStructure:
    def test_a_landfall_fix_is_kept_with_its_flag(self, tmp_path) -> None:
        """Landfall fixes sit OFF the 6-hourly grid - Katrina's is at 1100Z -
        and they are the ones that matter most for an onshore asset, so they
        are the easiest to lose by resampling to a regular interval."""
        tracks = _load(KATRINA, tmp_path)
        landfall = tracks[tracks["record_id"] == "L"]
        assert len(landfall) == 1
        assert landfall["timestamp"].iloc[0].hour == 11

    def test_extratropical_fixes_are_flagged_not_dropped(self, tmp_path) -> None:
        """Sandy's New Jersey landfall was extratropical and still destructive."""
        tracks = _load(WRAPPED, tmp_path)
        assert tracks["status"].iloc[0] == "EX"
        assert not bool(tracks["is_tropical"].iloc[0])

    def test_hurricane_status_is_tropical(self, tmp_path) -> None:
        tracks = _load(KATRINA, tmp_path)
        assert tracks["is_tropical"].all()

    def test_min_year_filters(self, tmp_path) -> None:
        tracks = _load(KATRINA + OLD_STORM, tmp_path, min_year=2000)
        assert tracks["timestamp"].dt.year.min() >= 2000

    def test_an_empty_payload_is_an_error_not_an_empty_frame(
        self, tmp_path,
    ) -> None:
        """A silent empty frame is this repo's recurring failure mode."""
        with pytest.raises(RuntimeError, match="no fixes"):
            _load("not a best track file\n", tmp_path)


@pytest.mark.unit
class TestCoordinatePlausibility:
    def test_a_clean_frame_passes_and_reports(self, tmp_path) -> None:
        stats = H.assert_coordinates_plausible(_load(KATRINA, tmp_path))
        assert stats["fixes"] == 2
        assert stats["atlantic_fraction"] == pytest.approx(1.0)

    def test_an_off_globe_fix_is_caught(self, tmp_path) -> None:
        tracks = _load(KATRINA, tmp_path)
        tracks.loc[0, "longitude"] = -358.5
        with pytest.raises(RuntimeError, match="off the globe"):
            H.assert_coordinates_plausible(tracks)

    def test_a_pacific_crossover_is_not_treated_as_an_error(
        self, tmp_path,
    ) -> None:
        """Bonnie 2022 crossed into the Pacific and HURDAT2 kept tracking it,
        so its 136.9 W fixes are the observation, not a sign error."""
        tracks = _load(KATRINA, tmp_path)
        tracks.loc[0, "longitude"] = -136.9
        stats = H.assert_coordinates_plausible(tracks)
        assert stats["atlantic_fraction"] < 1.0


@pytest.mark.unit
class TestTheWindField:
    @staticmethod
    def _fix(**overrides) -> pd.Series:
        base = {
            "latitude": 29.0, "longitude": -90.0,
            "max_wind_mps": 64.0 * H.KNOTS_TO_MPS * 2.0,
        }
        for threshold, radius_nm in ((34, 200.0), (50, 120.0), (64, 90.0)):
            for quadrant in H.QUADRANTS:
                base[f"r{threshold}_{quadrant}_km"] = (
                    radius_nm * H.NAUTICAL_MILE_KM
                )
        base.update(overrides)
        return pd.Series(base)

    def test_the_wind_falls_off_with_distance(self) -> None:
        fix = self._fix()
        # Due north of the centre at increasing range.
        lats = np.array([29.2, 30.0, 31.0, 33.0, 36.0])
        lons = np.full_like(lats, -90.0)
        wind = H.wind_at_points(fix, lats, lons)
        assert np.all(np.diff(wind) < 0.0), wind

    def test_the_centre_is_at_most_vmax(self) -> None:
        fix = self._fix()
        wind = H.wind_at_points(fix, np.array([29.0]), np.array([-90.0]))
        assert wind[0] == pytest.approx(float(fix["max_wind_mps"]))

    def test_the_34_kt_radius_reads_about_34_kt(self) -> None:
        """The field must honour the radii it is built from."""
        fix = self._fix()
        # 200 nm north of 29 N is 370.4 km, about 3.332 degrees of latitude.
        wind = H.wind_at_points(
            fix, np.array([29.0 + 370.4 / 111.195]), np.array([-90.0]),
        )
        assert wind[0] / H.KNOTS_TO_MPS == pytest.approx(34.0, abs=1.5)

    def test_a_lopsided_storm_is_stronger_on_its_strong_side(self) -> None:
        """Quadrant asymmetry is most of why the radii are worth reading."""
        fix = self._fix()
        fix["r34_NE_km"] = 400.0 * H.NAUTICAL_MILE_KM
        fix["r34_SW_km"] = 60.0 * H.NAUTICAL_MILE_KM
        north = H.wind_at_points(fix, np.array([33.0]), np.array([-88.0]))
        south = H.wind_at_points(fix, np.array([25.0]), np.array([-92.0]))
        assert north[0] > south[0]

    def test_a_fix_with_no_measured_radii_returns_zeros(self) -> None:
        """"No wind field available" rather than a fabricated one."""
        fix = self._fix()
        for threshold in H.RADII_THRESHOLDS_KT:
            for quadrant in H.QUADRANTS:
                fix[f"r{threshold}_{quadrant}_km"] = float("nan")
        wind = H.wind_at_points(fix, np.array([29.5]), np.array([-90.0]))
        assert wind.tolist() == [0.0]

    def test_a_weak_storm_with_no_64kt_radius_still_has_a_field(self) -> None:
        """R64 = 0 on a tropical storm is a TRUE absence, unlike a pre-2004
        zero, and must not remove the 34 and 50 kt bands with it."""
        fix = self._fix(max_wind_mps=45.0 * H.KNOTS_TO_MPS)
        for quadrant in H.QUADRANTS:
            fix[f"r64_{quadrant}_km"] = 0.0
        wind = H.wind_at_points(fix, np.array([30.0]), np.array([-90.0]))
        assert wind[0] > 0.0

    def test_the_field_never_exceeds_vmax(self) -> None:
        fix = self._fix()
        rng = np.random.default_rng(4)
        lats = rng.uniform(20.0, 40.0, 200)
        lons = rng.uniform(-100.0, -80.0, 200)
        wind = H.wind_at_points(fix, lats, lons)
        assert wind.max() <= float(fix["max_wind_mps"]) + 1e-9

    def test_distance_is_a_great_circle_not_a_degree_difference(self) -> None:
        """One degree of longitude is 111 km at the equator and 87 km at
        30 N; a flat difference would stretch every storm east-west."""
        at_equator = H._great_circle_km(
            np.array(0.0), np.array(0.0), np.array(0.0), np.array(1.0),
        )
        at_thirty = H._great_circle_km(
            np.array(30.0), np.array(0.0), np.array(30.0), np.array(1.0),
        )
        assert at_equator == pytest.approx(111.19, abs=0.2)
        assert at_thirty == pytest.approx(96.49, abs=0.2)


@pytest.mark.unit
class TestTheConformanceCheck:
    def test_it_rejects_a_scaled_wind(self, tmp_path) -> None:
        """The whole point: a unit slip must not pass."""
        tracks = _load(KATRINA, tmp_path)
        tracks["max_wind_kt"] = tracks["max_wind_kt"] * 0.5144
        with pytest.raises(RuntimeError, match="KATRINA peaks"):
            H.assert_known_storms(tracks)

    def test_it_rejects_a_missing_storm(self, tmp_path) -> None:
        tracks = _load(KATRINA, tmp_path)
        with pytest.raises(RuntimeError, match="absent"):
            H.assert_known_storms(tracks)

    def test_it_rejects_a_renamed_storm(self, tmp_path) -> None:
        tracks = _load(KATRINA, tmp_path)
        tracks["name"] = "RITA"
        with pytest.raises(RuntimeError, match="named"):
            H.assert_known_storms(tracks)

    def test_the_published_values_are_the_documented_ones(self) -> None:
        """Pinned so nobody 'fixes' the table to match a broken reader."""
        assert H.KNOWN_STORMS["AL122005"] == ("KATRINA", 150, 902)
        assert H.KNOWN_STORMS["AL182012"] == ("SANDY", 100, 940)
        assert H.KNOWN_STORMS["AL142018"] == ("MICHAEL", 140, 919)
