"""Tests for the unified RI dashboard renderer.

This module had no test coverage at all, which mattered because it is the only
thing a reader actually sees: ``compute_insights`` produces every number the
synthesis panels quote, and a wrong one is a confidently-stated falsehood on
a page rather than a stack trace. The 47 MB artifact it writes is verified by
parsing the rendered figures, but that needs real data and minutes of
rendering, so what follows targets the pure seams instead.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("plotly")

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples"))

import h3
import render_ri_unified_dashboard as R
from generate_all_hazards import HAZARDS

SPECS = {spec.key: spec for spec in HAZARDS}


def _gold(
    key: str = "flood",
    *,
    n_cells: int = 8,
    n_days: int = 40,
    values: np.ndarray | None = None,
) -> tuple[object, pd.DataFrame]:
    """A minimal gold frame carrying exactly what the renderer reads."""
    spec = SPECS[key]
    cells = sorted(h3.grid_disk(h3.latlng_to_cell(41.8, -71.4, 9), 3))[:n_cells]
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    rng = np.random.default_rng(7)
    frames = []
    for i, cell in enumerate(cells):
        lat, lon = h3.cell_to_latlng(cell)
        series = (
            rng.uniform(0.0, 1.0, n_days) if values is None else values[i]
        )
        frames.append(pd.DataFrame({
            "h3_index_res9": cell, "date": dates,
            "centroid_lat": lat, "centroid_lon": lon,
            spec.index_col: series,
            f"{spec.index_col}_cumulative_total": np.cumsum(series),
        }))
    return spec, pd.concat(frames, ignore_index=True)


def _collection(name: str = "Narragansett Bay") -> dict:
    ring = [[-71.46, 41.62], [-71.44, 41.62], [-71.44, 41.64], [-71.46, 41.62]]
    return {
        "type": "FeatureCollection",
        "features": [{
            "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {"GNIS_Name": name},
        }],
    }


@pytest.mark.unit
class TestTheSurveyedWaterGate:
    """Surveyed hydrography belongs on the main map for the hazards it bears
    on, and nowhere else - a lake on the galloping page would imply a
    relevance that is not there."""

    @staticmethod
    def _figure():
        import plotly.graph_objects as go

        return go.Figure()

    def test_flood_gets_it(self) -> None:
        figure = self._figure()
        assert R.add_surveyed_water(figure, {"ocean": _collection()}, "flood")
        assert any("Ocean" in (t.name or "") for t in figure.data)

    def test_soil_gets_it_too(self) -> None:
        figure = self._figure()
        assert R.add_surveyed_water(figure, {"ocean": _collection()}, "soil")

    def test_a_non_water_hazard_does_not(self) -> None:
        figure = self._figure()
        assert not R.add_surveyed_water(
            figure, {"ocean": _collection()}, "galloping",
        )
        assert len(figure.data) == 0

    def test_no_surveyed_data_is_not_an_error(self) -> None:
        """Offline runs have no NHD cache and must still render."""
        figure = self._figure()
        assert not R.add_surveyed_water(figure, None, "flood")
        assert not R.add_surveyed_water(figure, {}, "flood")

    def test_every_water_hazard_in_the_gate_is_a_real_hazard(self) -> None:
        """A typo in WATER_HAZARDS silently draws nothing, forever."""
        assert set(R.WATER_HAZARDS) <= set(SPECS)

    def test_the_dense_themes_start_hidden_here_as_well(self) -> None:
        figure = self._figure()
        R.add_surveyed_water(
            figure,
            {"ocean": _collection(), "rivers": _collection("Brook")},
            "flood",
        )
        hidden = {
            t.name: t.visible for t in figure.data
            if "Rivers" in (t.name or "")
        }
        assert hidden and set(hidden.values()) == {"legendonly"}


@pytest.mark.unit
class TestTheInsightsAreArithmeticallyRight:
    """Every synthesis panel quotes these, so a wrong one is a false claim on
    the page rather than a crash."""

    def test_the_cell_count_is_distinct_cells_not_rows(self) -> None:
        _, gold = _gold(n_cells=6, n_days=40)
        spec = SPECS["flood"]
        assert R.compute_insights(spec, gold)["n_cells"] == 6

    def test_the_daily_mean_matches_the_frame(self) -> None:
        spec, gold = _gold()
        insights = R.compute_insights(spec, gold)
        assert insights["daily_mean"] == pytest.approx(
            gold[spec.index_col].mean(),
        )

    def test_the_daily_peak_is_the_maximum_single_value(self) -> None:
        spec, gold = _gold()
        insights = R.compute_insights(spec, gold)
        assert insights["daily_peak"] == pytest.approx(
            gold[spec.index_col].max(),
        )

    def test_the_peak_day_is_the_day_of_the_highest_daily_mean(self) -> None:
        spec, gold = _gold()
        insights = R.compute_insights(spec, gold)
        by_day = gold.groupby("date")[spec.index_col].mean()
        assert insights["peak_day"] == by_day.idxmax()

    def test_the_cumulative_total_uses_the_per_cell_maximum(self) -> None:
        """The cumulative column is monotone per cell, so its own max is the
        cell's total; summing the column instead would multiply by the day
        count."""
        spec, gold = _gold()
        insights = R.compute_insights(spec, gold)
        expected = gold.groupby("h3_index_res9")[
            f"{spec.index_col}_cumulative_total"
        ].max()
        assert insights["cum_max"] == pytest.approx(expected.max())
        assert insights["total_burden"] == pytest.approx(expected.sum())

    def test_a_uniform_field_has_a_concentration_ratio_of_one(self) -> None:
        """The ratio is the headline "is this hazard concentrated" number, and
        a flat field must read as perfectly even rather than as 0 or inf."""
        values = np.full((8, 40), 0.5)
        spec, gold = _gold(values=values)
        insights = R.compute_insights(spec, gold)
        assert insights["concentration_ratio"] == pytest.approx(1.0)
        assert insights["hot_share"] == pytest.approx(
            insights["hot_fraction_cells"], abs=1e-9,
        )

    def test_a_single_hot_cell_leaves_the_ratio_undefined(self) -> None:
        """With one cell hot out of eight the median hex carries nothing, so
        the 90/50 ratio has a zero denominator. NaN is the honest value here -
        what must not happen is it reaching a reader, which is covered below."""
        values = np.zeros((8, 40))
        values[0] = 1.0
        spec, gold = _gold(values=values)
        insights = R.compute_insights(spec, gold)
        assert np.isnan(insights["concentration_ratio"])
        assert insights["hot_share"] == pytest.approx(1.0)

    def test_the_directional_means_partition_the_cells(self) -> None:
        """north/south and east/west are each a split of the same cells, so a
        swapped sign would show up as both being the extreme."""
        spec, gold = _gold()
        insights = R.compute_insights(spec, gold)
        overall = gold[spec.index_col].mean()
        for low, high in (("south_mean", "north_mean"),
                          ("west_mean", "east_mean")):
            assert min(insights[low], insights[high]) <= overall + 1e-9
            assert max(insights[low], insights[high]) >= overall - 1e-9

    def test_the_season_shares_sum_to_one(self) -> None:
        spec, gold = _gold(n_days=365)
        shares = R.compute_insights(spec, gold)["season_share"]
        assert sum(shares.values()) == pytest.approx(1.0)

    def test_the_monthly_series_covers_every_month_present(self) -> None:
        spec, gold = _gold(n_days=365)
        insights = R.compute_insights(spec, gold)
        assert set(insights["monthly_mean"].index) == set(
            pd.to_datetime(gold["date"]).dt.month.unique(),
        )


@pytest.mark.unit
class TestTheSynthesisPanelsQuoteTheInsights:
    """The panels are where numbers reach a reader. A panel that silently
    drops one reads as a complete statement."""

    def test_the_overview_names_the_cell_count_and_the_peak(self) -> None:
        spec, gold = _gold()
        insights = R.compute_insights(spec, gold)
        html = R._overview_synthesis(spec, insights)
        assert str(insights["n_cells"]) in html
        assert f"{insights['daily_peak']:.2f}" in html
        assert insights["peak_day"].strftime("%b %d") in html

    def test_the_spatial_panel_names_the_concentration(self) -> None:
        spec, gold = _gold()
        insights = R.compute_insights(spec, gold)
        html = R._spatial_synthesis(spec, insights)
        assert f"{insights['concentration_ratio']:.2f}" in html

    def test_the_temporal_panel_names_the_peak_month(self) -> None:
        spec, gold = _gold(n_days=365)
        insights = R.compute_insights(spec, gold)
        html = R._temporal_synthesis(spec, insights)
        assert R._month_name(insights["peak_month"]) in html

    def test_every_panel_returns_balanced_markup(self) -> None:
        """An unclosed div swallows the rest of the page."""
        spec, gold = _gold(n_days=365)
        insights = R.compute_insights(spec, gold)
        for builder in (R._overview_synthesis, R._spatial_synthesis,
                        R._temporal_synthesis, R._cumulative_synthesis):
            html = builder(spec, insights)
            assert html.count("<div") == html.count("</div>"), builder.__name__

    def test_a_panel_never_emits_nan_at_a_reader(self) -> None:
        """A single hot cell leaves several ratios degenerate, and "nan" on a
        page is worse than an omission."""
        values = np.zeros((8, 40))
        values[0] = 1.0
        spec, gold = _gold(values=values)
        insights = R.compute_insights(spec, gold)
        for builder in (R._overview_synthesis, R._spatial_synthesis,
                        R._temporal_synthesis, R._cumulative_synthesis):
            html = builder(spec, insights)
            # Word-bounded, because a substring search for "nan" matches
            # "domiNANt season" - the same mistake as grepping a rendered
            # page for a token instead of matching the value.
            leak = re.search(r"\bnan\b|\binf\b|\bNaN\b", html)
            context = (
                html[max(0, leak.start() - 60):leak.end() + 20] if leak else ""
            )
            assert leak is None, f"{builder.__name__}: {context!r}"


@pytest.mark.unit
class TestTheOfflineWiring:
    """The pages reached three external hosts before this; cdn.plot.ly being
    unavailable meant no charts at all, not a degraded page."""

    def test_the_default_basemap_needs_no_tiles(self) -> None:
        from hazard_platform.viz import offline

        assert R.BASEMAP == offline.OFFLINE_BASEMAP

    def test_the_state_outline_is_a_trace_not_a_layer(self) -> None:
        """With no basemap there is nothing to orient against, and a layout
        ``layers`` entry would also not be toggleable."""
        import plotly.graph_objects as go
        from shapely.geometry import Polygon

        figure = go.Figure()
        R.add_state_outline(
            figure, Polygon([(-71.9, 41.1), (-71.1, 41.1), (-71.1, 42.0)]),
        )
        assert len(figure.data) == 1
        assert figure.layout.mapbox.layers in (None, ())

    def test_a_multipolygon_state_draws_every_part(self) -> None:
        """Rhode Island is islands as well as mainland; dropping them would
        silently crop Block Island off the outline."""
        import plotly.graph_objects as go
        from shapely.geometry import MultiPolygon, Polygon

        one = Polygon([(-71.9, 41.1), (-71.1, 41.1), (-71.1, 42.0)])
        two = Polygon([(-71.6, 41.15), (-71.5, 41.15), (-71.5, 41.25)])
        single, multi = go.Figure(), go.Figure()
        R.add_state_outline(single, one)
        R.add_state_outline(multi, MultiPolygon([one, two]))
        assert len(list(multi.data[0].lon)) > len(list(single.data[0].lon))
