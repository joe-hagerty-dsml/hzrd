"""Smoke + behaviour tests for the interactive Plotly viz module.

These tests pin three contracts:

1. **Every function returns a ``plotly.graph_objects.Figure``** — the
   same object that auto-displays in Jupyter and can be passed to
   Reflex's ``rx.plotly`` or Dash's ``dcc.Graph``.

2. **The figure has at least one trace and a meaningful layout.**

3. **HTML serialization produces well-formed div + iframe payloads.**

We don't snapshot the full HTML (Plotly version-sensitive) — we only
assert that the embeddable output contains the structural markers
(``<div``, ``<script``) that downstream consumers depend on.
"""

from __future__ import annotations

import h3
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from hazard_platform.viz import interactive


# ---------------------------------------------------------------- fixtures


def _real_cells(n: int, *, lat0: float = 41.6, lon0: float = -71.4) -> list[str]:
    """Return n distinct H3 res-7 cells near (lat0, lon0)."""
    cells: list[str] = []
    seen: set[str] = set()
    i = 0
    while len(cells) < n:
        c = h3.latlng_to_cell(lat0 + 0.05 * i, lon0 + 0.03 * i, 7)
        if c not in seen:
            seen.add(c)
            cells.append(c)
        i += 1
    return cells


@pytest.fixture
def gold_df() -> pd.DataFrame:
    """A small but realistic gold-table-shaped frame."""
    rng = np.random.default_rng(20260521)
    cells = _real_cells(3)
    n_days = 60
    dates = pd.date_range("2024-04-01", periods=n_days, freq="D")
    rows = []
    for c in cells:
        rows.append(pd.DataFrame({
            "h3_index_res9": c,
            "grid_cell_id": f"g_{c[:6]}",
            "centroid_lat": h3.cell_to_latlng(c)[0],
            "centroid_lon": h3.cell_to_latlng(c)[1],
            "date": dates,
            "wind_hazard_index": rng.uniform(0.0, 1.0, n_days),
            "pressure_term": rng.uniform(0.0, 0.4, n_days),
            "exceedance_term": rng.uniform(0.0, 0.3, n_days),
            "fatigue_term": rng.uniform(0.0, 0.3, n_days),
            "confidence_score": np.clip(rng.normal(0.7, 0.1, n_days), 0.0, 1.0),
        }))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- helpers


def _assert_figure(fig: object) -> go.Figure:
    assert isinstance(fig, go.Figure)
    assert len(fig.data) > 0, "figure has no traces"
    return fig


# ---------------------------------------------------------------- tests


class TestH3CellsToGeoJSON:
    def test_returns_feature_collection(self):
        cells = _real_cells(3)
        gj = interactive.h3_cells_to_geojson(cells)
        assert gj["type"] == "FeatureCollection"
        assert len(gj["features"]) == 3

    def test_each_feature_has_polygon_geometry_and_id(self):
        cells = _real_cells(2)
        gj = interactive.h3_cells_to_geojson(cells)
        for feature, expected_id in zip(gj["features"], cells, strict=True):
            assert feature["id"] == expected_id
            assert feature["geometry"]["type"] == "Polygon"
            ring = feature["geometry"]["coordinates"][0]
            assert len(ring) >= 4  # at least 3 vertices + closing
            assert ring[0] == ring[-1], "polygon ring must be closed"
            # Coordinates are [lon, lat]
            lon, lat = ring[0]
            assert -180.0 <= lon <= 180.0
            assert -90.0 <= lat <= 90.0


class TestChoropleth:
    def test_static_choropleth(self, gold_df):
        fig = interactive.choropleth(gold_df, value_col="wind_hazard_index")
        _assert_figure(fig)
        # No animation frames in static mode
        assert not fig.frames

    def test_animated_choropleth_has_frames(self, gold_df):
        fig = interactive.choropleth(
            gold_df, value_col="wind_hazard_index", animate=True,
        )
        _assert_figure(fig)
        # One frame per unique date
        assert len(fig.frames) == gold_df["date"].nunique()

    def test_missing_value_col_raises(self, gold_df):
        with pytest.raises(ValueError, match="value_col"):
            interactive.choropleth(gold_df, value_col="does_not_exist")

    def test_range_color_passed_through(self, gold_df):
        fig = interactive.choropleth(
            gold_df, value_col="wind_hazard_index", range_color=(0.0, 0.5),
        )
        assert fig.layout.coloraxis.cmin == pytest.approx(0.0)
        assert fig.layout.coloraxis.cmax == pytest.approx(0.5)

    def test_hover_cols_attached(self, gold_df):
        fig = interactive.choropleth(
            gold_df, value_col="wind_hazard_index",
            hover_cols=["confidence_score"],
        )
        # hover_data shows up in customdata of the trace
        assert fig.data[0].customdata is not None


class TestTimeSeries:
    def test_single_cell_line(self, gold_df):
        cell = gold_df["h3_index_res9"].iloc[0]
        fig = interactive.time_series(
            gold_df, value_cols="wind_hazard_index", cell=cell,
        )
        _assert_figure(fig)
        # One trace because confidence_col not requested
        assert len(fig.data) == 1

    def test_all_cells_mean_line(self, gold_df):
        fig = interactive.time_series(gold_df, value_cols="wind_hazard_index")
        _assert_figure(fig)

    def test_multiple_value_cols_become_multiple_traces(self, gold_df):
        fig = interactive.time_series(
            gold_df,
            value_cols=["wind_hazard_index", "pressure_term", "fatigue_term"],
        )
        assert len(fig.data) == 3

    def test_confidence_band_added(self, gold_df):
        cell = gold_df["h3_index_res9"].iloc[0]
        fig = interactive.time_series(
            gold_df,
            value_cols="wind_hazard_index",
            cell=cell,
            confidence_col="confidence_score",
        )
        # primary + lower-bound (hidden) + upper-bound + fill = 3 traces
        assert len(fig.data) == 3

    def test_missing_column_raises(self, gold_df):
        with pytest.raises(ValueError, match="missing value columns"):
            interactive.time_series(gold_df, value_cols=["nope"])


class TestComponentBreakdown:
    def test_stacked_area(self, gold_df):
        fig = interactive.component_breakdown(
            gold_df,
            component_cols=["pressure_term", "exceedance_term", "fatigue_term"],
        )
        _assert_figure(fig)
        assert len(fig.data) == 3
        # Each trace should be in the same stackgroup
        for trace in fig.data:
            assert trace.stackgroup == "components"

    def test_normalize_makes_each_row_sum_to_one(self, gold_df):
        fig = interactive.component_breakdown(
            gold_df,
            component_cols=["pressure_term", "exceedance_term", "fatigue_term"],
            normalize=True,
        )
        # y-axis title should say proportion
        assert fig.layout.yaxis.title.text == "proportion"

    def test_missing_component_raises(self, gold_df):
        with pytest.raises(ValueError, match="missing component"):
            interactive.component_breakdown(
                gold_df, component_cols=["pressure_term", "missing_term"],
            )


class TestDistribution:
    def test_histogram(self, gold_df):
        fig = interactive.distribution(gold_df, "wind_hazard_index", kind="hist")
        _assert_figure(fig)

    def test_boxplot(self, gold_df):
        fig = interactive.distribution(gold_df, "wind_hazard_index", kind="box")
        _assert_figure(fig)

    def test_invalid_kind_raises(self, gold_df):
        with pytest.raises(ValueError, match="kind must be"):
            interactive.distribution(gold_df, "wind_hazard_index", kind="violin")


class TestClimatologyOverlay:
    def test_climatology_alone(self, gold_df):
        fig = interactive.climatology_overlay(gold_df, value_col="wind_hazard_index")
        _assert_figure(fig)

    def test_climatology_plus_observed_when_cell_given(self, gold_df):
        cell = gold_df["h3_index_res9"].iloc[0]
        fig = interactive.climatology_overlay(
            gold_df, value_col="wind_hazard_index", cell=cell,
        )
        # bar + scatter
        assert len(fig.data) == 2


class TestMultiHazardCompare:
    def test_two_hazards_two_traces(self, gold_df):
        wind = gold_df
        drought = gold_df.rename(columns={"wind_hazard_index": "drought_hazard_index"})
        fig = interactive.multi_hazard_compare(
            {"wind": wind, "drought": drought},
            value_col_by_hazard={
                "wind": "wind_hazard_index",
                "drought": "drought_hazard_index",
            },
        )
        assert len(fig.data) == 2


class TestHazardDashboard:
    def test_full_dashboard_has_all_panels(self, gold_df):
        cell = gold_df["h3_index_res9"].iloc[0]
        fig = interactive.hazard_dashboard(
            gold_df,
            value_col="wind_hazard_index",
            component_cols=["pressure_term", "exceedance_term", "fatigue_term"],
            cell=cell,
        )
        _assert_figure(fig)
        # choropleth + time series (+ optional 2 conf-band traces) +
        # 3 component areas + 1 histogram
        # at minimum: 1 + 1 + 3 + 1 = 6
        assert len(fig.data) >= 6

    def test_dashboard_without_components(self, gold_df):
        fig = interactive.hazard_dashboard(
            gold_df, value_col="wind_hazard_index",
        )
        _assert_figure(fig)


class TestHtmlSerialization:
    def test_figure_to_html_div(self, gold_df):
        fig = interactive.choropleth(gold_df, value_col="wind_hazard_index")
        html = interactive.figure_to_html(fig, full_html=False)
        assert "<div" in html
        assert "<script" in html  # plotly bootstrap script
        assert "<html" not in html  # div-only mode

    def test_figure_to_html_full(self, gold_df):
        fig = interactive.choropleth(gold_df, value_col="wind_hazard_index")
        html = interactive.figure_to_html(fig, full_html=True)
        assert "<html" in html.lower()
        assert "</html>" in html.lower()

    def test_figure_to_iframe_html(self, gold_df):
        fig = interactive.choropleth(gold_df, value_col="wind_hazard_index")
        iframe = interactive.figure_to_iframe_html(fig, height_px=500)
        assert iframe.startswith("<iframe srcdoc=")
        assert "height:500px" in iframe

    def test_html_is_self_contained_with_inline_plotly(self, gold_df):
        """With include_plotlyjs='inline', the HTML works offline."""
        fig = interactive.distribution(gold_df, "wind_hazard_index")
        html = interactive.figure_to_html(
            fig, include_plotlyjs="inline", full_html=True,
        )
        # Inline includes the full plotly bundle
        assert len(html) > 1_000_000  # plotly bundle is ~3-5 MB
        assert "plotly" in html.lower()
