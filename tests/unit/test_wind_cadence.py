"""The wind pipeline's cadence: what a window means when the input is hourly.

Every temporal operator in Section 8 windows by ROW COUNT. That is correct
and invisible while the input is daily, and it is the whole difficulty in
feeding the model the hourly ASOS observations it was written for: the same
``window=7`` means a week on daily rows and seven HOURS on hourly ones, with
no error, no NaN and the column still named ``_7d``.

Three distinct claims are tested here, because they fail independently:

1. A daily run is unchanged. Verified bitwise against the pre-change
   pipeline over all 40 output columns, and pinned below by golden value so
   a later edit to the cadence code cannot drift it.
2. A window stated in days covers that many days at any cadence.
3. A declared cadence that disagrees with the data stops the run.
"""

from __future__ import annotations

import datetime

import numpy as np
import pandas as pd
import pytest

from hazard_platform.hazards.wind import kernels
from hazard_platform.hazards.wind.config import WindHazardModelConfig
from hazard_platform.hazards.wind.pipeline import WindHazardPipeline

CELLS = ("cell_A", "cell_B", "cell_C")


def _support() -> pd.DataFrame:
    """Three cells spanning open coast to rough inland terrain."""
    return pd.DataFrame({
        "h3_index_res9": list(CELLS),
        "h3_res7": ["p7"] * 3,
        "h3_res8": ["p8"] * 3,
        "centroid_lat": [41.5, 41.6, 41.7],
        "centroid_lon": [-71.5, -71.4, -71.3],
        "z0_m": [0.03, 0.5, 1.2],
        "slope_deg": [1.0, 8.0, 20.0],
        "distance_to_coast_km": [1.0, 15.0, 60.0],
        "marine_exposure": [0.9, 0.3, 0.02],
        "gust_factor": [1.4, 1.55, 1.7],
        "grid_cell_id": ["c0", "c1", "c2"],
    })


def _wind(freq: str, periods: int, *, gust: bool = False) -> pd.DataFrame:
    """A deterministic wind frame at an arbitrary cadence."""
    rng = np.random.default_rng(20261020)
    stamps = pd.date_range("2023-01-01", periods=periods, freq=freq)
    rows = []
    for cell_i, cell in enumerate(CELLS):
        for step, stamp in enumerate(stamps):
            speed = float(
                6.0 + 3.0 * np.sin(step / 9.0 + cell_i) + rng.normal(0, 1.5)
            )
            record = {
                "h3_index_res9": cell,
                "timestamp": stamp,
                "wind_speed_mps": speed,
                "wind_direction_deg": float((200 + 40 * np.sin(step / 5.0)) % 360),
            }
            if gust:
                record["gust_speed_mps"] = speed * 1.35
            rows.append(record)
    return pd.DataFrame(rows)


@pytest.mark.unit
class TestADailyRunIsUnchanged:
    """The committed daily numbers, which the cadence work must not move.

    These are not invented expectations: the full 40-column output of this
    exact fixture was compared row by row against the pipeline as it stood
    before the cadence change and found bitwise identical. The values below
    are a sample of that comparison, kept so the property survives.

    It holds for an arithmetic reason worth stating: the accumulating terms
    are divided by the resolved sample rate, which is exactly 1.0 for daily
    input, and division by 1.0 is exact in IEEE-754. It is not a tolerance.
    """

    #: The PHYSICS columns: ``(row, exceedance_7d,
    #: windowed_cumulative_7d, cumulative_exposure, fatigue_damage,
    #: variability_7d, gust_factor)``. These are what the bitwise
    #: comparison covered, and they must not move for any CADENCE reason.
    #:
    #: They moved on 2026-10-22 for a reason that is not cadence: the
    #: roughness factor was corrected from a gain to a ratio, so every
    #: speed downstream of the exposure factor changed. The previous set
    #: was
    #:
    #:   (0,   0.0, 109.9658,   109.9658, 12092.4816,   0.0,    1.4)
    #:   (6,   5.0, 4017.7664,  4017.7664, 3136125.5511, 371.9457, 1.4)
    #:   (7,   6.0, 4552.6927,  4662.6585, 3552011.3491, 310.6223, 1.4)
    #:   (119, 6.0, 3831.5268, 58609.161, 43003892.4738, 129.0663, 1.4)
    #:   (120, 1.0, 383.6683,   383.6683, 147201.3562,   0.0,    1.55)
    #:   (200, 1.0, 1224.8921, 21025.0555, 7723560.2113, 141.3972, 1.55)
    #:   (359, 1.0, 2102.1948, 24270.8292, 7289135.7787, 84.5015, 1.7)
    #:
    #: and the pressure-derived columns fall by about 5.7x, which is
    #: (2.390/1.0)^2 - the old factor at this fixture's roughness, squared
    #: because q goes as v^2. ``gust_factor`` is unchanged, as it must be:
    #: it is upstream of the exposure correction.
    #:
    #: NOTE A LOSS OF COVERAGE. ``exceedance_count_7d`` is now 0.0 in all
    #: seven rows, where it was 0, 5, 6, 6, 1, 1, 1. The fixture's winds
    #: never reach the 25 m/s site threshold once the inflation is gone, so
    #: this table no longer exercises that term at all - it only pins it at
    #: zero. The term IS still exercised, by
    #: ``test_a_daily_mean_that_does_cross_overstates_the_duration``, which
    #: was added with speeds chosen to cross on their own merits rather
    #: than on the back of a 2.4x gain.
    #: Moved again, later the same day, when Section 2's percentile clip
    #: was defaulted OFF - it had made a day's value depend on weather
    #: that came after it. Only the ACCUMULATING columns move, and only
    #: from row 119 on: ``cumulative_exposure`` 10258.9256 -> 10269.5380,
    #: 5737.5206 -> 5746.5120 and 6461.3321 -> 6474.9641, with
    #: ``fatigue_damage`` following. The clip was binding on a handful of
    #: days in this fixture, so the per-day columns are unchanged and the
    #: difference only shows up once it has been summed. THE INDEX DID NOT
    #: MOVE AT ALL, which is why ``GOLDEN_INDEX`` below is untouched by
    #: this change.
    GOLDEN_TERMS = (
        (0, 0.0000, 19.2484, 19.2484, 370.5000, 0.0000, 1.4000),
        (6, 0.0000, 703.2683, 703.2683, 96087.3450, 65.1052, 1.4000),
        (7, 0.0000, 796.9016, 816.1500, 108829.6162, 54.3712, 1.4000),
        (119, 0.0000, 670.6690, 10269.5380, 1322991.2690, 22.5917, 1.4000),
        (120, 0.0000, 104.6991, 104.6991, 10961.9048, 0.0000, 1.5500),
        (200, 0.0000, 334.2604, 5746.5120, 578831.7031, 38.5858, 1.5500),
        (359, 0.0000, 559.6421, 6474.9641, 520731.8863, 22.4958, 1.7000),
    )

    #: The INDEX is pinned separately, because it is not the same kind of
    #: claim. The terms above are physics and must be invariant; the index
    #: is a weighted blend, so a deliberate change to the weights moves it
    #: and should.
    #:
    #: These values are from the ONE-TERM index. The five-term version gave
    #: 0.505887, 0.641205, 0.636368, 0.633337, 0.530263, 0.535003 and
    #: 0.548527 for the same rows; the four non-pressure terms were dropped
    #: after ``examples/measure_wind_term_subsets.py`` measured that each
    #: of them subtracts skill. The terms above did NOT move when that
    #: happened, which is the point of splitting the two tables.
    #: Values from the FIXED-REFERENCE index, 2026-10-22. The previous set
    #: - 0.519614, 0.651197, 0.616614, 0.562446, 0.569908, 0.503455,
    #: 0.545877 - came from min-max against the run's own extremes, so every
    #: one was a function of which cells happened to be in the call. These
    #: do not move when the cell set changes, which is asserted below.
    #:
    #: Then the CORRECTED ROUGHNESS FACTOR moved them again, on the same
    #: day: 0.071814, 0.552455, 0.421154, 0.223806, 0.250559, 0.014862 and
    #: 0.164744 became the values below. Because the index is now a fixed
    #: fraction of a design pressure, this is readable rather than
    #: arbitrary - row 6 fell from 0.55 to 0.097, i.e. from "half of the
    #: ASCE design load" to "a tenth of it", and the tenth is right. The
    #: old figure was a 2.4x exposure gain squared into the pressure.
    GOLDEN_INDEX = (
        (0, 0.012570), (6, 0.096702), (7, 0.073719), (119, 0.039175),
        (120, 0.068375), (200, 0.004056), (359, 0.043858),
    )

    @pytest.fixture(scope="class")
    def daily(self) -> pd.DataFrame:
        return WindHazardPipeline().run(_wind("D", 120), _support())

    def test_the_golden_daily_TERMS_are_unmoved(self, daily) -> None:
        columns = (
            "exceedance_count_7d", "windowed_cumulative_7d",
            "cumulative_exposure", "fatigue_damage", "variability_7d",
            "gust_factor",
        )
        for row, *expected in self.GOLDEN_TERMS:
            actual = daily.iloc[row]
            for name, want in zip(columns, expected, strict=True):
                assert actual[name] == pytest.approx(want, abs=1e-4), (
                    f"row {row} column {name}"
                )

    def test_the_golden_daily_INDEX_matches_the_shipped_weights(
        self, daily,
    ) -> None:
        for row, want in self.GOLDEN_INDEX:
            assert daily.iloc[row]["hazard_index"] == pytest.approx(
                want, abs=1e-5,
            ), f"row {row} hazard_index"

    def test_daily_input_resolves_to_one_sample_per_day(self) -> None:
        """The divisor must be exactly 1.0, not approximately."""
        pipeline = WindHazardPipeline()
        panel = self._one_panel(pipeline, _wind("D", 30))
        assert pipeline._resolve_cadence(panel) == 1.0

    def test_a_seven_day_window_is_still_seven_rows_daily(self) -> None:
        assert WindHazardPipeline()._window_rows(7, 1.0) == 7

    @staticmethod
    def _one_panel(pipeline, wind):
        from hazard_platform.foundation.temporal import panels as _panels

        sorted_wind = _panels.sort_for_panels(wind, date_col="timestamp")
        return _panels.build_cell_panels(
            sorted_wind, date_col="timestamp",
            keep_cells=pipeline._build_support_lookup(_support()),
        )[0]


@pytest.mark.unit
class TestAWindowInDaysCoversThatManyDays:
    """The property the whole change exists to establish."""

    @pytest.mark.parametrize(
        ("samples_per_day", "expected_rows"),
        [(1.0, 7), (4.0, 28), (24.0, 168), (2.0, 14)],
    )
    def test_seven_days_converts_to_the_matching_row_count(
        self, samples_per_day, expected_rows,
    ) -> None:
        assert WindHazardPipeline()._window_rows(
            7, samples_per_day,
        ) == expected_rows

    def test_a_window_never_collapses_to_zero_rows(self) -> None:
        """Sub-daily windows on daily data round to one row, not none."""
        assert WindHazardPipeline()._window_rows(0.25, 1.0) == 1


@pytest.mark.unit
class TestCadenceIsMeasuredFromTheData:
    """Inference, and the resolution trap that made it wrong at first."""

    def _panel(self, wind):
        from hazard_platform.foundation.temporal import panels as _panels

        pipeline = WindHazardPipeline()
        sorted_wind = _panels.sort_for_panels(wind, date_col="timestamp")
        return _panels.build_cell_panels(
            sorted_wind, date_col="timestamp",
            keep_cells=pipeline._build_support_lookup(_support()),
        )[0]

    @pytest.mark.parametrize(
        ("freq", "expected"),
        [("D", 1.0), ("12h", 2.0), ("6h", 4.0), ("1h", 24.0), ("30min", 48.0)],
    )
    def test_the_cadence_is_read_off_the_time_axis(self, freq, expected) -> None:
        panel = self._panel(_wind(freq, 48))
        assert WindHazardPipeline._measure_cadence(panel) == pytest.approx(
            expected,
        )

    def test_the_measurement_does_not_depend_on_datetime_RESOLUTION(self) -> None:
        """A ``datetime64[us]`` axis must measure the same as ``[ns]``.

        This failed. The first version divided ``DatetimeIndex.asi8`` by
        1e9, but ``asi8`` is in the index's own unit - a frame built from
        Python ``datetime`` objects lands on microseconds and one built by
        ``pd.date_range`` on nanoseconds. Six-hourly data was reported as
        22-second data, a 1000x error, and the only reason it surfaced is
        that the number was absurd. A 1000x error on the window itself
        would not have looked absurd at all.
        """
        base = _wind("6h", 32)
        nanos = base.copy()
        nanos["timestamp"] = base["timestamp"].astype("datetime64[ns]")
        micros = base.copy()
        micros["timestamp"] = base["timestamp"].astype("datetime64[us]")
        # The premise: these really are different dtypes, and a frame built
        # from Python datetimes lands on the microsecond one by default.
        assert nanos["timestamp"].dtype != micros["timestamp"].dtype
        built_from_datetimes = pd.DataFrame({
            "timestamp": [
                datetime.datetime(t.year, t.month, t.day, t.hour)
                for t in base["timestamp"]
            ],
        })
        assert built_from_datetimes["timestamp"].dtype == micros["timestamp"].dtype

        from_nanos = WindHazardPipeline._measure_cadence(self._panel(nanos))
        from_micros = WindHazardPipeline._measure_cadence(self._panel(micros))
        assert from_nanos == pytest.approx(4.0)
        assert from_micros == pytest.approx(4.0)

    def test_an_outage_does_not_move_the_measurement(self) -> None:
        """The median is the statistic, so one long gap is not a cadence."""
        hourly = _wind("1h", 72)
        kept = hourly[
            (hourly["timestamp"] < "2023-01-01 10:00")
            | (hourly["timestamp"] > "2023-01-02 12:00")
        ]
        assert WindHazardPipeline._measure_cadence(
            self._panel(kept),
        ) == pytest.approx(24.0)

    def test_a_single_sample_has_no_cadence_to_measure(self) -> None:
        panel = self._panel(_wind("D", 1))
        assert WindHazardPipeline._measure_cadence(panel) is None

    def test_an_unmeasurable_axis_falls_back_to_daily(self) -> None:
        panel = self._panel(_wind("D", 1))
        assert WindHazardPipeline()._resolve_cadence(panel) == 1.0


@pytest.mark.unit
class TestADeclaredCadenceIsAnAssertion:
    """Declaring the cadence makes a mismatch stop the run."""

    def _config(self, samples_per_day: float | None) -> WindHazardModelConfig:
        config = WindHazardModelConfig()
        config.cadence.samples_per_day = samples_per_day
        return config

    def test_hourly_declared_against_daily_data_raises(self) -> None:
        pipeline = WindHazardPipeline(self._config(24.0))
        with pytest.raises(ValueError, match="samples_per_day"):
            pipeline.run(_wind("D", 30), _support())

    def test_daily_declared_against_hourly_data_raises(self) -> None:
        """The dangerous direction: a 7-HOUR window named ``_7d``."""
        pipeline = WindHazardPipeline(self._config(1.0))
        with pytest.raises(ValueError, match="rescale all five temporal"):
            pipeline.run(_wind("1h", 240), _support())

    def test_a_matching_declaration_runs(self) -> None:
        pipeline = WindHazardPipeline(self._config(24.0))
        result = pipeline.run(_wind("1h", 240), _support())
        assert len(result) == 3 * 240

    def test_the_message_names_the_fix(self) -> None:
        pipeline = WindHazardPipeline(self._config(24.0))
        with pytest.raises(ValueError) as caught:
            pipeline.run(_wind("D", 30), _support())
        message = str(caught.value)
        assert "1 for daily gridMET" in message
        assert "24 for hourly ASOS" in message

    def test_the_check_can_be_switched_off(self) -> None:
        config = self._config(24.0)
        config.cadence.verify_against_data = False
        # Runs, with windows 24x the data's true span - which is why this
        # is opt-out rather than the default.
        assert len(WindHazardPipeline(config).run(_wind("D", 30), _support()))


@pytest.mark.unit
class TestHourlyInputSeesWithinDayStructure:
    """What the cadence work actually buys the model."""

    def test_a_short_violent_gust_is_invisible_to_a_daily_mean(self) -> None:
        """One three-hour squall against an otherwise calm fortnight.

        The daily mean of that day is barely raised; the hourly series
        carries the squall at full strength. This is the gust and duration
        blindness the wind hazard's validation note describes, measured on
        the index rather than argued.
        """
        stamps = pd.date_range("2023-01-01", periods=14 * 24, freq="1h")
        squall = (stamps >= "2023-01-07 13:00") & (stamps < "2023-01-07 16:00")
        hourly = pd.DataFrame({
            "h3_index_res9": "cell_A",
            "timestamp": stamps,
            "wind_speed_mps": np.where(squall, 32.0, 4.0),
            "wind_direction_deg": 200.0,
        })
        daily = (
            hourly.set_index("timestamp")
            .resample("D")
            .agg({"h3_index_res9": "first", "wind_speed_mps": "mean",
                  "wind_direction_deg": "mean"})
            .reset_index()
        )

        support = _support().head(1)
        hourly_out = WindHazardPipeline().run(hourly, support)
        daily_out = WindHazardPipeline().run(daily, support)

        hourly_peak = hourly_out["wind_speed_gust_mps"].max()
        daily_peak = daily_out["wind_speed_gust_mps"].max()
        # Without the cadence-equivalent outlier clip this assertion fails
        # BACKWARDS: the squall is 3 of 336 hourly samples, under the 1 %
        # the 99th-percentile clip discards, so the hourly peak came out
        # LOWER than the daily mean's. See _outlier_percentiles.
        assert hourly_peak > 3 * daily_peak

        # The duration term now shows something sharper than it used to.
        # This comment previously said the daily run DOES cross the 25 m/s
        # threshold because "exposure amplifies the squall day's mean about
        # fourfold" - and it did, because roughness_factor was a gain with
        # no reference roughness. With the two-step log-law conversion the
        # squall day's 7.5 m/s mean reaches the site at about 16.7 m/s and
        # never crosses at all, so the daily arm misses the squall
        # ENTIRELY rather than overstating its duration. That is a cleaner
        # statement of what this test is named for.
        #
        # The overstatement property is real too, and now has its own test
        # below with a scenario whose daily mean does cross.
        daily_days = daily_out["exceedance_count_7d"].max()
        hourly_days = hourly_out["exceedance_count_7d"].max()
        assert daily_days == pytest.approx(0.0, abs=1e-9), (
            "the daily mean should not reach 25 m/s at the site"
        )
        assert hourly_days == pytest.approx(3 / 24, abs=1e-4)

    def test_a_daily_mean_that_does_cross_overstates_the_duration(self) -> None:
        """The less obvious half of the cadence argument.

        When the daily mean IS high enough to cross the threshold, the
        daily run counts the WHOLE DAY as above it while the hourly run
        counts the three hours that actually were - so the daily figure
        overstates the duration eightfold. Sub-daily input is not only
        about seeing peaks the mean hides; it is about not inflating the
        ones it does see.

        The speeds are higher than the test above because a correct
        exposure factor no longer multiplies the mean fourfold. This
        scenario is chosen so the daily mean crosses on its own merits.
        """
        stamps = pd.date_range("2023-01-01", periods=14 * 24, freq="1h")
        squall = (stamps >= "2023-01-07 13:00") & (stamps < "2023-01-07 16:00")
        hourly = pd.DataFrame({
            "h3_index_res9": "cell_A",
            "timestamp": stamps,
            "wind_speed_mps": np.where(squall, 50.0, 12.0),
            "wind_direction_deg": 200.0,
        })
        daily = (
            hourly.set_index("timestamp")
            .resample("D")
            .agg({"h3_index_res9": "first", "wind_speed_mps": "mean",
                  "wind_direction_deg": "mean"})
            .reset_index()
        )
        support = _support().head(1)
        hourly_out = WindHazardPipeline().run(hourly, support)
        daily_out = WindHazardPipeline().run(daily, support)

        daily_days = daily_out["exceedance_count_7d"].max()
        hourly_days = hourly_out["exceedance_count_7d"].max()
        assert daily_days == pytest.approx(1.0, abs=1e-9)
        assert hourly_days == pytest.approx(3 / 24, abs=1e-4)
        assert daily_days > 7 * hourly_days

    def test_exceedance_is_reported_in_day_equivalents(self) -> None:
        """Three hours above threshold is 0.125 days, not 3.

        A raw sample count would read 24x higher on hourly input than on
        daily for the same weather, which would make the term's min-max
        normalisation incomparable between runs at different cadence.
        """
        stamps = pd.date_range("2023-01-01", periods=10 * 24, freq="1h")
        squall = (stamps >= "2023-01-05 00:00") & (stamps < "2023-01-05 03:00")
        hourly = pd.DataFrame({
            "h3_index_res9": "cell_A",
            "timestamp": stamps,
            # Above the 25 m/s t1 threshold once the gust factor applies.
            "wind_speed_mps": np.where(squall, 40.0, 2.0),
            "wind_direction_deg": 200.0,
        })
        out = WindHazardPipeline().run(hourly, _support().head(1))
        assert out["exceedance_count_7d"].max() == pytest.approx(3 / 24, abs=1e-9)


@pytest.mark.unit
class TestTheMeasuredGustReplacesTheSynthesizedOne:
    """``gust_speed_mps`` where present, ``gust_factor * V`` otherwise."""

    @staticmethod
    def _measured() -> WindHazardModelConfig:
        config = WindHazardModelConfig()
        config.gust.measured_column = "gust_speed_mps"
        return config

    def test_a_column_being_PRESENT_is_not_a_request_to_use_it(self) -> None:
        """Presence-detection silently re-points the physics.

        The integration suite's shared met fixture already carried a random
        ``gust_speed_mps`` that nothing consumed. Detecting the measured
        gust by column presence made that fixture drive the pressure term
        of callers that had never asked, and a test contrasting a 2 m/s
        cell with a 10 m/s one quietly started measuring the fixture's
        unrelated gust. So the default must ignore the column entirely.
        """
        assert WindHazardModelConfig().gust.measured_column is None
        with_column = WindHazardPipeline().run(
            _wind("D", 60, gust=True), _support(),
        )
        without_column = WindHazardPipeline().run(_wind("D", 60), _support())
        assert np.array_equal(
            with_column["wind_speed_gust_mps"].to_numpy(),
            without_column["wind_speed_gust_mps"].to_numpy(),
            equal_nan=True,
        )

    def test_naming_an_absent_column_raises(self) -> None:
        """Rather than falling back and reporting no difference."""
        with pytest.raises(ValueError, match="measured_column"):
            WindHazardPipeline(self._measured()).run(_wind("D", 30), _support())

    def test_a_measured_gust_changes_the_gust_speed(self) -> None:
        without = WindHazardPipeline().run(_wind("D", 60), _support())
        with_gust = WindHazardPipeline(self._measured()).run(
            _wind("D", 60, gust=True), _support(),
        )
        assert not np.allclose(
            without["wind_speed_gust_mps"], with_gust["wind_speed_gust_mps"],
        )

    def test_the_reported_factor_is_the_observed_ratio(self) -> None:
        """1.35 was measured, so 1.35 is reported - not the cell's 1.4."""
        out = WindHazardPipeline(self._measured()).run(
            _wind("D", 60, gust=True), _support(),
        )
        assert out["gust_factor"].dropna().to_numpy() == pytest.approx(
            1.35, abs=1e-6,
        )

    def test_an_observed_ratio_below_g_min_is_NOT_clipped_up(self) -> None:
        """A gust equal to the sustained wind means no gust was reported.

        Clipping that up to ``g_min`` of 1.1 would invent a 10 % gust the
        station never saw - the exact mirror of the reader's rule that a
        blank gust column is not a zero. The synthesized path clips a
        per-cell assumption; a measurement is not an assumption.
        """
        wind = _wind("D", 60)
        wind["gust_speed_mps"] = wind["wind_speed_mps"]
        out = WindHazardPipeline(self._measured()).run(wind, _support())
        ratios = out["gust_factor"].dropna().to_numpy()
        assert ratios == pytest.approx(1.0, abs=1e-6)
        assert WindHazardModelConfig().gust.g_min == 1.1

    def test_an_observed_ratio_above_g_max_is_NOT_clipped_down(self) -> None:
        wind = _wind("D", 60)
        wind["gust_speed_mps"] = wind["wind_speed_mps"] * 2.6
        out = WindHazardPipeline(self._measured()).run(wind, _support())
        assert out["gust_factor"].dropna().to_numpy() == pytest.approx(
            2.6, abs=1e-6,
        )
        assert WindHazardModelConfig().gust.g_max == 2.0

    def test_a_missing_gust_column_leaves_the_synthesized_path_alone(
        self,
    ) -> None:
        out = WindHazardPipeline().run(_wind("D", 60), _support())
        by_cell = out.groupby("h3_index_res9")["gust_factor"].unique()
        assert sorted(float(v[0]) for v in by_cell) == [1.4, 1.55, 1.7]

    def test_an_unusable_gust_withdraws_coverage(self) -> None:
        """The pressure term is computed from the gust, so a NaN gust is
        not a covered sample even though the sustained wind is fine."""
        wind = _wind("D", 60, gust=True)
        wind.loc[wind.index[:5], "gust_speed_mps"] = np.nan
        out = WindHazardPipeline(self._measured()).run(wind, _support())
        assert not out["coverage_flag"].all()


@pytest.mark.unit
class TestTheIndexIsNowOneTerm:
    """What dropping the four non-pressure terms actually did.

    ``examples/measure_wind_term_subsets.py`` scored all 31 non-empty
    subsets of the five terms over three forcings and two labels, keeping
    the shipped relative weights inside each subset so nothing was fitted.
    ``pressure`` alone won five of the six cells and the out-of-fold
    selection chose it in every fold of all five, worth up to +0.155 AUC
    over the five-term blend.

    The consequence is worth asserting rather than assuming: the index is
    now a monotone relabelling of ``dynamic_pressure_pa``, and carries no
    information that column does not.
    """

    @pytest.fixture(scope="class")
    def gold(self) -> pd.DataFrame:
        return WindHazardPipeline().run(_wind("D", 90), _support())

    def test_only_the_pressure_term_carries_weight(self) -> None:
        weights = WindHazardModelConfig().hazard_index
        assert weights.a_pressure == 1.0
        assert weights.b_exceedance == 0.0
        assert weights.c_variability == 0.0
        assert weights.d_cumulative == 0.0
        assert weights.e_fatigue == 0.0

    def test_the_index_ranks_exactly_as_the_pressure_term_does(
        self, gold,
    ) -> None:
        """Spearman 1.0, not approximately: a logistic of a positive
        multiple of one min-max column is that column's own ordering."""
        pressure = gold["dynamic_pressure_pa"].to_numpy()
        index = gold["hazard_index"].to_numpy()
        usable = np.isfinite(pressure) & np.isfinite(index)
        assert usable.sum() > 100
        order = np.argsort(pressure[usable], kind="stable")
        assert np.all(np.diff(index[usable][order]) >= -1e-12)

    def test_the_dropped_terms_are_still_EMITTED(self, gold) -> None:
        """Zeroed in the blend, not deleted from the output.

        They remain meaningful descriptions of the wind that the
        dashboards and downstream work read; they are just not evidence
        about where damage occurs.
        """
        for column in (
            "exceedance_count_7d", "variability_7d",
            "windowed_cumulative_7d", "fatigue_damage",
        ):
            assert column in gold.columns
            assert gold[column].notna().any()

    def test_the_output_range_is_the_one_five_terms_gave(self, gold) -> None:
        """Why the weight is 1.0 rather than the 0.30 it carried as one of
        five. AUC could not tell the difference; the VALUE can.

        At 0.30 the index would span sigmoid(0)..sigmoid(0.3), which is
        0.500..0.574 - a fourteenth of its nominal range - and every chart
        and threshold reading it would silently compress.
        """
        index = gold["hazard_index"].dropna()
        assert index.min() >= 0.0
        # The index IS the fraction of design pressure, so it must fall
        # short of 1.0 unless the weather actually reaches design level.
        # Under min-max the maximum was ALWAYS sigmoid(1) = 0.7311 whatever
        # the weather, because the windiest row in the call defined the top
        # of the scale by construction - a ceiling always attained tells
        # you nothing. A floor of 0.0 now means no load rather than the
        # sigmoid's 0.5, which read as mid-range hazard on a calm day.
        assert index.max() < 1.0
        assert index.min() < 0.05

    def test_the_index_does_not_depend_on_the_cell_set(self) -> None:
        """The comparability property min-max could not provide.

        A cell's index must be identical whether it is run alone or beside
        others. Under min-max it was not: the windiest row in the call set
        the top of the scale, so adding a stormier neighbour lowered this
        cell's index without its weather changing.
        """
        met, support = _wind("D", 120), _support()
        cell = "cell_A"
        together = WindHazardPipeline().run(met, support)
        alone = WindHazardPipeline().run(
            met[met["h3_index_res9"] == cell],
            support[support["h3_index_res9"] == cell],
        )
        mine = together[together["h3_index_res9"] == cell].reset_index(drop=True)
        np.testing.assert_allclose(
            mine["hazard_index"].to_numpy(),
            alone["hazard_index"].to_numpy(), equal_nan=True,
        )

    def test_a_missing_pressure_yields_NaN_not_a_number(self) -> None:
        """With four zero weights, a NaN pressure leaves nothing weighted.

        It must come out NaN rather than as sigmoid(0) = 0.5, which would
        read as a real mid-range hazard. This also covers the divide-by-
        zero the zeroed weights introduced: ``weight_sums`` now reaches
        zero whenever pressure is missing, where before it needed all five
        terms to be missing.
        """
        values = np.array([np.nan, 0.5])
        result = kernels.hazard_index(
            values, values, values, values, values,
            a=1.0, b=0.0, c=0.0, d=0.0, e=0.0,
        )
        assert np.isnan(result[0])
        # The index IS the weighted term now, not a sigmoid of it: a single
        # fixed-reference term is already bounded [0, 1].
        assert result[1] == pytest.approx(0.5)

    def test_zero_weights_do_not_warn(self) -> None:
        """The guarded divisor, asserted as an absence of warnings."""
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            kernels.hazard_index(
                np.array([np.nan, 0.5]), np.array([0.2, 0.2]),
                np.array([0.2, 0.2]), np.array([0.2, 0.2]),
                np.array([0.2, 0.2]),
                a=1.0, b=0.0, c=0.0, d=0.0, e=0.0,
            )


@pytest.mark.unit
class TestTheKernelDefaultsCannotDriftFromTheConfig:
    """Two copies of the weights exist; they must stay one model.

    ``WindHazardPipeline`` always passes ``config.hazard_index`` explicitly,
    so the kernel's own defaults are reachable only by a direct caller - a
    test, a notebook, an ad-hoc analysis. That makes a divergence between
    them SILENT in exactly the places where someone is trying to understand
    the model: the pipeline would run the shipped weights while a direct
    call ran the retired ones, and both would look fine.

    This is the same shape as the humidity-column defect and the
    duplicate-caveat drift: a second copy of a fact that nothing compares.
    """

    def test_every_default_matches_the_config(self) -> None:
        import inspect

        shipped = WindHazardModelConfig().hazard_index
        defaults = {
            name: parameter.default
            for name, parameter in inspect.signature(
                kernels.hazard_index,
            ).parameters.items()
            if parameter.default is not inspect.Parameter.empty
        }
        assert defaults == {
            "a": shipped.a_pressure,
            "b": shipped.b_exceedance,
            "c": shipped.c_variability,
            "d": shipped.d_cumulative,
            "e": shipped.e_fatigue,
        }

    def test_calling_without_weights_gives_the_shipped_model(self) -> None:
        """The property the matching defaults are FOR."""
        rng = np.random.default_rng(7)
        terms = [rng.uniform(0, 1, 200) for _ in range(5)]
        shipped = WindHazardModelConfig().hazard_index
        explicit = kernels.hazard_index(
            *terms,
            a=shipped.a_pressure, b=shipped.b_exceedance,
            c=shipped.c_variability, d=shipped.d_cumulative,
            e=shipped.e_fatigue,
        )
        np.testing.assert_array_equal(kernels.hazard_index(*terms), explicit)


@pytest.mark.unit
class TestTheClipDoesNotLookAhead:
    """A day's hazard must not depend on weather that came after it.

    Section 2's percentile clip was ON by default at 1 / 99, and it is per
    SERIES - so a cell's bound was its own 99th percentile over whatever
    record it happened to be given. That makes the output a function of the
    window, not of the weather: extend the record to include a later storm
    and the storm raises the percentile, which moves days that were already
    scored.

    This is the same defect as per-run min-max normalisation, which was
    removed from the index for the same reason, except in time rather than
    space. It is worth a test of its own because it is invisible to every
    accuracy metric - both answers look perfectly plausible.
    """

    @staticmethod
    def _series(n_days: int, storm_from: int | None) -> pd.DataFrame:
        cell = _support().head(1)["h3_index_res9"].iloc[0]
        days = pd.date_range("2020-01-01", periods=n_days, freq="D")
        # Continuous variation, deterministic seed. A two-valued series
        # would NOT exercise the defect: the leak needs some early days to
        # sit above the short record's own percentile so that the clip
        # actually binds on them in one run and not the other.
        speed = 5.0 + np.random.default_rng(7).normal(0.0, 1.0, n_days)
        if storm_from is not None:
            speed[storm_from:storm_from + 10] = 28.0
        return pd.DataFrame({
            "h3_index_res9": cell, "timestamp": days,
            "wind_speed_mps": speed, "wind_direction_deg": 200.0,
        })

    def _run(self, frame: pd.DataFrame, low: float, high: float) -> pd.Series:
        config = WindHazardModelConfig()
        config.outlier_percentile_low = low
        config.outlier_percentile_high = high
        out = WindHazardPipeline(config).run(frame, _support().head(1))
        out.index = pd.to_datetime(out["timestamp"]).dt.normalize()
        return out["dynamic_pressure_pa"]

    def test_the_shipped_default_is_window_independent(self) -> None:
        """The first 300 days must score identically either way."""
        short = self._run(self._series(300, None), 0.0, 100.0)
        long_ = self._run(self._series(400, 350), 0.0, 100.0)
        common = short.index.intersection(long_.index)
        assert len(common) == 300
        pd.testing.assert_series_equal(
            short.loc[common], long_.loc[common], check_names=False,
        )

    def test_the_old_default_looked_ahead(self) -> None:
        """Pinning the defect, so re-enabling the clip cannot hide it.

        At 1 / 99 the same 300 days move because of a storm on day 350.
        Measured: 7 rows differ, by up to 10.14 Pa.
        """
        short = self._run(self._series(300, None), 1.0, 99.0)
        long_ = self._run(self._series(400, 350), 1.0, 99.0)
        common = short.index.intersection(long_.index)
        delta = (long_.loc[common] - short.loc[common]).abs()
        assert delta.max() > 1.0, (
            "the clip is supposed to leak the future here; if this passes "
            "cleanly the fixture has stopped exercising the defect"
        )

    def test_the_shipped_default_keeps_the_observed_maximum(self) -> None:
        """The clip made the output smaller than its own input.

        On the validation footprint the adjusted gust maxed at 24.70 m/s
        against a raw observed gust of 38.58. Exposure factors are around
        1.1-1.3, so the adjusted peak must EXCEED the raw peak, not fall
        below it.
        """
        frame = self._series(400, 350)
        config = WindHazardModelConfig()
        out = WindHazardPipeline(config).run(frame, _support().head(1))
        raw_peak = frame["wind_speed_mps"].max()
        assert out["wind_speed_gust_mps"].max() > raw_peak


@pytest.mark.unit
class TestTheCoastalGateInThePipeline:
    """End to end, because the wiring is where this can go wrong.

    The kernel can be correct while the pipeline hands it the wrong
    column, a default bearing, or the alignment of the wrong axis.
    """

    @staticmethod
    def _shore_support(bearing: float | None) -> pd.DataFrame:
        support = _support().head(1).copy()
        support["marine_exposure"] = 1.0
        support["distance_to_coast_km"] = 0.0
        if bearing is not None:
            support["nearest_coast_bearing_deg"] = bearing
        return support

    @staticmethod
    def _met(support: pd.DataFrame, direction: float) -> pd.DataFrame:
        return pd.DataFrame({
            "h3_index_res9": support["h3_index_res9"].iloc[0],
            "timestamp": pd.date_range("2023-01-01", periods=8, freq="D"),
            "wind_speed_mps": 20.0,
            "wind_direction_deg": direction,
        })

    def test_an_offshore_gale_loses_the_bonus_and_keeps_its_wind(self) -> None:
        support = self._shore_support(180.0)
        onshore = WindHazardPipeline().run(self._met(support, 180.0), support)
        offshore = WindHazardPipeline().run(self._met(support, 0.0), support)
        assert onshore["coastal_factor"].iloc[0] == pytest.approx(1.3)
        assert offshore["coastal_factor"].iloc[0] == pytest.approx(1.0)
        # The wind itself survives: still the terrain-adjusted speed, not 0.
        assert offshore["wind_speed_coastal_adj_mps"].iloc[0] > 15.0
        assert (
            offshore["wind_speed_coastal_adj_mps"].iloc[0]
            == pytest.approx(offshore["wind_speed_terrain_adj_mps"].iloc[0])
        )

    def test_a_missing_bearing_assumes_onshore_and_says_so(
        self, caplog,
    ) -> None:
        """The conservative fallback, but never a silent one.

        A default bearing would put the coast in a fixed direction for
        every cell and gate the wind against it - a wrong answer wearing
        the clothes of a right one. So an absent bearing means "unknown",
        the alignment falls back to 1.0, and the run warns.
        """
        support = self._shore_support(None)
        with caplog.at_level("WARNING"):
            out = WindHazardPipeline().run(self._met(support, 0.0), support)
        assert out["coastal_factor"].iloc[0] == pytest.approx(1.3)
        assert any(
            "treated as ONSHORE" in r.getMessage() for r in caplog.records
        ), "the fallback must announce itself"

    def test_a_missing_wind_direction_also_announces_itself(
        self, caplog,
    ) -> None:
        """The quiet half of the same fallback.

        A NaN direction disables the onshore gate just as completely as a
        missing bearing, and the first version of this warned only about
        the bearing - so a footprint whose met frame carried no wind
        direction would have run with an inert gate and said nothing. A
        gate that is silently inert looks exactly like a gate that passed.
        """
        support = self._shore_support(180.0)
        met = self._met(support, 0.0)
        met["wind_direction_deg"] = np.nan
        with caplog.at_level("WARNING"):
            out = WindHazardPipeline().run(met, support)
        assert out["coastal_factor"].iloc[0] == pytest.approx(1.3)
        assert any(
            "NO wind direction" in r.getMessage() for r in caplog.records
        ), "an inert gate must announce itself"

    def test_an_inland_cell_does_not_warn(self) -> None:
        """No bearing is needed where the amplification cannot act."""
        support = _support().head(1).copy()
        support["marine_exposure"] = 0.0
        support["distance_to_coast_km"] = 400.0
        out = WindHazardPipeline().run(self._met(support, 0.0), support)
        assert out["coastal_factor"].iloc[0] == pytest.approx(1.0)

    def test_the_canonical_column_name_is_accepted(self) -> None:
        """``nearest_coast_bearing_deg`` is what the gold schema carries;
        ``coast_bearing_deg`` is what the sensitivity harnesses use. Both
        must work, or one of them silently takes the unknown-bearing path.
        """
        canonical = self._shore_support(180.0)
        short = _support().head(1).copy()
        short["marine_exposure"] = 1.0
        short["distance_to_coast_km"] = 0.0
        short["coast_bearing_deg"] = 180.0
        a = WindHazardPipeline().run(self._met(canonical, 0.0), canonical)
        b = WindHazardPipeline().run(self._met(short, 0.0), short)
        assert a["coastal_factor"].iloc[0] == pytest.approx(1.0)
        assert b["coastal_factor"].iloc[0] == pytest.approx(1.0)


@pytest.mark.unit
class TestTheTopographicGateInThePipeline:
    """End to end, because the wiring is where this can go wrong."""

    @staticmethod
    def _support_at(tpi: float | None, slope_deg: float = 25.0) -> pd.DataFrame:
        support = _support().head(1).copy()
        support["slope_deg"] = slope_deg
        if tpi is not None:
            support["tpi_500m"] = tpi
        return support

    @staticmethod
    def _met(support: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({
            "h3_index_res9": support["h3_index_res9"].iloc[0],
            "timestamp": pd.date_range("2023-01-01", periods=6, freq="D"),
            "wind_speed_mps": 20.0,
            "wind_direction_deg": 200.0,
        })

    def _exposure(self, tpi: float | None, slope_deg: float = 25.0) -> float:
        support = self._support_at(tpi, slope_deg)
        out = WindHazardPipeline().run(self._met(support), support)
        return float(out["exposure_factor"].iloc[0])

    def test_a_crest_and_a_hollow_at_the_SAME_slope_differ(self) -> None:
        """The discrimination the model could not previously see at all."""
        crest = self._exposure(60.0)
        uniform = self._exposure(0.0)
        hollow = self._exposure(-60.0)
        assert crest > uniform > hollow
        assert crest / hollow > 1.4, (
            "a 25 degree crest and a 25 degree hollow are not the same wind"
        )

    def test_a_missing_tpi_assumes_a_crest_and_says_so(self, caplog) -> None:
        """Conservative, never silent.

        NaN rather than 0.0 when the column is absent: a zero TPI is a
        real and specific claim - uniform slope, no speed-up - so
        defaulting to it would quietly cancel the slope term everywhere
        instead of admitting the input is missing.
        """
        with caplog.at_level("WARNING"):
            blind = self._exposure(None)
        assert blind > self._exposure(0.0), "falls back to treating it as a crest"
        assert any(
            "treated as a CREST" in r.getMessage() for r in caplog.records
        ), "the fallback must announce itself"

    def test_flat_ground_does_not_warn(self) -> None:
        """No position is needed where there is no slope to accelerate over."""
        support = self._support_at(None, slope_deg=0.0)
        out = WindHazardPipeline().run(self._met(support), support)
        assert float(out["exposure_factor"].iloc[0]) == pytest.approx(
            self._exposure(0.0, slope_deg=0.0),
        )

    def test_the_configured_tpi_column_is_the_one_read(self) -> None:
        """A pipeline can be correct while reading the wrong radius.

        ``tpi_30m`` finds the ditch beside a road; ``tpi_2000m`` the range
        the hill belongs to. If the config says 500 m and the pipeline
        reads something else, every number here is still plausible.
        """
        config = WindHazardModelConfig()
        config.terrain.tpi_column = "tpi_2000m"
        support = _support().head(1).copy()
        support["slope_deg"] = 25.0
        support["tpi_500m"] = 60.0      # a crest at 500 m
        support["tpi_2000m"] = -60.0    # a hollow at 2 km
        out = WindHazardPipeline(config).run(self._met(support), support)
        assert float(out["exposure_factor"].iloc[0]) < 1.0, (
            "it must read tpi_2000m, which says hollow"
        )
