"""Tests for the USGS NWIS streamflow reader.

Three things here fail quietly rather than loudly, and each has a test.

The RDB format carries a width line (``5s 15s 50s ...``) between the header and
the first record. Read as data it makes every column a string and prepends one
junk row - no exception, just a frame that no longer parses to numbers.

NWIS names its value columns per time series, like ``12345_00060_00003``, so
they cannot be addressed by a fixed name and must be found by suffix.

And the high-flow label is defined per gauge for a reason that a pooled
threshold would silently destroy: discharge scales with drainage area, so one
threshold in cubic feet per second selects large basins and calls them flooded
every day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.sources import streamflow as SF

SITE_RDB = b"""# comment line
# another
agency_cd\tsite_no\tstation_nm\tdec_lat_va\tdec_long_va\tdrain_area_va
5s\t15s\t50s\t16s\t16s\t8s
USGS\t01106000\tADAMSVILLE BROOK\t41.5583\t-71.1292\t8.0
USGS\t01109403\tTEN MILE RIVER\t41.8309\t-71.3503\t53.1
USGS\t09999999\tBIG REGULATED RIVER\t40.0\t-100.0\t12000
USGS\t08888888\tNO AREA REPORTED\t40.5\t-100.5\t
"""

DV_RDB = b"""# comment
agency_cd\tsite_no\tdatetime\t12345_00060_00003\t12345_00060_00003_cd
5s\t15s\t20d\t14n\t10s
USGS\t01106000\t2019-01-01\t12.5\tA
USGS\t01106000\t2019-01-02\t400.0\tA
USGS\t01106000\t2019-01-03\t9.1\tP Ice
USGS\t01106000\t2019-01-04\t11.0\tA e
"""


@pytest.mark.unit
class TestRdbParsing:
    def test_the_format_width_line_is_not_read_as_data(self) -> None:
        frame = SF._read_rdb(SITE_RDB)
        assert len(frame) == 4, frame
        assert "5s" not in frame["agency_cd"].tolist()
        assert frame["site_no"].iloc[0] == "01106000"

    def test_comment_lines_are_skipped(self) -> None:
        frame = SF._read_rdb(SITE_RDB)
        assert not frame["agency_cd"].str.startswith("#").any()

    def test_an_empty_payload_gives_an_empty_frame(self) -> None:
        assert SF._read_rdb(b"# only a comment\n").empty


@pytest.mark.unit
class TestDischargeColumns:
    def test_the_numbered_value_column_is_found_by_suffix(self, tmp_path) -> None:
        """``12345_00060_00003`` is per-time-series, so it cannot be hardcoded.

        The number differs per request, so a reader addressing a fixed column
        name works against whatever response it was written for and returns an
        empty frame against every other one.
        """
        (tmp_path / "nwis_dv_ri_2019-01-01_2019-01-04.rdb").write_bytes(DV_RDB)
        got = SF.fetch_daily_discharge(
            "RI", "2019-01-01", "2019-01-04",
            cache_dir=tmp_path, drop_suspect=False,
        )
        assert list(got.columns) == [
            "site_no", "date", "discharge_cfs", "qualifier",
        ], got.columns
        assert len(got) == 4, got
        assert got["discharge_cfs"].tolist() == [12.5, 400.0, 9.1, 11.0]
        assert got["discharge_cfs"].dtype.kind == "f"

    def test_a_differently_numbered_column_also_resolves(self, tmp_path) -> None:
        """Same payload, a different series number - must still parse."""
        renumbered = DV_RDB.replace(b"12345_00060_00003", b"98765_00060_00003")
        (tmp_path / "nwis_dv_ma_2019-01-01_2019-01-04.rdb").write_bytes(renumbered)
        got = SF.fetch_daily_discharge(
            "MA", "2019-01-01", "2019-01-04",
            cache_dir=tmp_path, drop_suspect=False,
        )
        assert len(got) == 4, got
        assert got["discharge_cfs"].tolist() == [12.5, 400.0, 9.1, 11.0]

    def test_suspect_qualifiers_are_dropped(self, tmp_path) -> None:
        name = "nwis_dv_ri_2019-01-01_2019-01-04.rdb"
        (tmp_path / name).write_bytes(DV_RDB)
        kept = SF.fetch_daily_discharge(
            "RI", "2019-01-01", "2019-01-04",
            cache_dir=tmp_path, drop_suspect=False,
        )
        dropped = SF.fetch_daily_discharge(
            "RI", "2019-01-01", "2019-01-04",
            cache_dir=tmp_path, drop_suspect=True,
        )
        assert len(kept) == 4, kept
        # The Ice day goes; "A e" (estimated) is not in the suspect list.
        assert len(dropped) == 3, dropped
        assert pd.Timestamp("2019-01-03") not in set(dropped["date"])

    def test_ice_affected_days_are_the_reason_this_filter_exists(self) -> None:
        """Winter ice disturbs the rating curve, and winter is when a
        freeze-driven hazard would be scored."""
        assert "Ice" in SF.SUSPECT_QUALIFIERS


@pytest.mark.unit
class TestGaugeFiltering:
    def test_large_basins_and_missing_areas_are_both_excluded(
        self, tmp_path,
    ) -> None:
        (tmp_path / "nwis_sites_ri.rdb").write_bytes(SITE_RDB)
        gauges = SF.fetch_gauges("RI", cache_dir=tmp_path)
        numbers = {g.site_no for g in gauges}
        assert numbers == {"01106000", "01109403"}, numbers
        assert "09999999" not in numbers, "12000 sq mi basin must be excluded"
        assert "08888888" not in numbers, (
            "a gauge with no reported drainage area must be dropped, not "
            "assumed small - guessing it admits the regulated rivers the "
            "filter exists to exclude"
        )

    def test_the_area_bound_is_configurable(self, tmp_path) -> None:
        (tmp_path / "nwis_sites_ri.rdb").write_bytes(SITE_RDB)
        gauges = SF.fetch_gauges(
            "RI", cache_dir=tmp_path, max_drain_area_sqmi=20.0,
        )
        assert {g.site_no for g in gauges} == {"01106000"}


@pytest.mark.unit
class TestHighFlowLabels:
    @staticmethod
    def _two_gauges(n: int = 400) -> pd.DataFrame:
        """A creek and a river, same shape, 1000x apart in magnitude."""
        rng = np.random.default_rng(7)
        shape = rng.lognormal(0.0, 1.0, n)
        dates = pd.date_range("2019-01-01", periods=n, freq="D")
        return pd.concat([
            pd.DataFrame({
                "site_no": "creek", "date": dates,
                "discharge_cfs": shape * 1.0, "qualifier": "A",
            }),
            pd.DataFrame({
                "site_no": "river", "date": dates,
                "discharge_cfs": shape * 1000.0, "qualifier": "A",
            }),
        ], ignore_index=True)

    def test_each_gauge_gets_its_own_threshold(self) -> None:
        labelled = SF.high_flow_labels(self._two_gauges())
        thresholds = labelled.groupby("site_no")["threshold_cfs"].first()
        assert thresholds["river"] > 100 * thresholds["creek"]

    def test_basin_size_does_not_change_the_positive_rate(self) -> None:
        """The point of the per-gauge definition, stated as a test.

        A creek and a river a thousandfold apart in discharge must both come
        out at ~5 % positives. A single pooled threshold would put the river at
        100 % and the creek at 0 %.
        """
        labelled = SF.high_flow_labels(self._two_gauges())
        rates = labelled.groupby("site_no")["high_flow"].mean()
        assert abs(rates["creek"] - 0.05) < 0.02, rates
        assert abs(rates["river"] - 0.05) < 0.02, rates
        assert abs(rates["creek"] - rates["river"]) < 0.01, rates

    def test_a_pooled_threshold_would_have_failed_this(self) -> None:
        """Pins the failure mode the per-gauge design avoids.

        With a pooled threshold EVERY positive lands on the large basin and the
        creek is never flagged, so the label stops meaning "running high" and
        starts meaning "is a big river". The river's own rate here is 10 %, not
        50 %: a pooled q95 over an even mix of the two sits at roughly the
        river's q90. The size of its rate is beside the point - that it holds
        100 % of the positives is the defect.
        """
        frame = self._two_gauges()
        pooled = frame["discharge_cfs"].quantile(0.95)
        flagged = frame["discharge_cfs"] > pooled
        creek = flagged[frame.site_no == "creek"].mean()
        river = flagged[frame.site_no == "river"].mean()
        assert creek == 0.0, creek
        assert river > 0.0, river
        share_on_river = flagged[frame.site_no == "river"].sum() / flagged.sum()
        assert share_on_river == 1.0, share_on_river

    def test_short_records_are_dropped(self) -> None:
        frame = self._two_gauges(n=400)
        short = frame[frame.site_no == "creek"].head(20)
        frame = pd.concat([frame[frame.site_no == "river"], short])
        labelled = SF.high_flow_labels(frame, min_days=180)
        assert set(labelled["site_no"]) == {"river"}

    def test_an_empty_frame_is_handled(self) -> None:
        empty = pd.DataFrame(
            columns=["site_no", "date", "discharge_cfs", "qualifier"],
        )
        assert SF.high_flow_labels(empty).empty
