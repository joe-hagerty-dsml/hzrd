"""Minimal Reflex app showcasing the hazard_platform interactive viz.

Run locally::

    pip install reflex
    cd examples/apps/reflex_starter
    reflex init      # one-time, picks blank template
    reflex run

Open http://localhost:3000.

The app produces a Wind hazard dashboard from synthetic data on each
request. To wire it to a real run, swap ``_build_demo_gold()`` for a
``pd.read_parquet("...wind_gold.parquet")`` call (or whatever your
storage layer exposes).
"""

from __future__ import annotations

import h3
import numpy as np
import pandas as pd
import reflex as rx

from hazard_platform.hazards.wind.pipeline import WindHazardPipeline
from hazard_platform.viz.interactive import (
    choropleth,
    component_breakdown,
    hazard_dashboard,
    time_series,
)


# ---------------------------------------------------------------------------
# Data layer — replace with your own gold-table loader
# ---------------------------------------------------------------------------


def _build_demo_gold() -> pd.DataFrame:
    """Synthesize a small Wind hazard gold output. Deterministic seed."""
    rng = np.random.default_rng(42)
    cells: list[str] = []
    seen: set[str] = set()
    i = 0
    while len(cells) < 5:
        c = h3.latlng_to_cell(41.6 + 0.05 * i, -71.4 + 0.03 * i, 7)
        if c not in seen:
            seen.add(c)
            cells.append(c)
        i += 1
    n_days = 120
    dates = pd.date_range("2024-04-01", periods=n_days, freq="D")
    grid = pd.DataFrame({
        "h3_index_res9": cells,
        "grid_cell_id": [f"g_{i}" for i in range(len(cells))],
        "h3_res7": [f"p_{i}" for i in range(len(cells))],
        "h3_res8": [f"m_{i}" for i in range(len(cells))],
        "centroid_lat": [h3.cell_to_latlng(c)[0] for c in cells],
        "centroid_lon": [h3.cell_to_latlng(c)[1] for c in cells],
        "z0_m": 0.5, "slope_deg": 2.0,
        "distance_to_coast_km": 12.0, "marine_exposure": 0.2, "gust_factor": 1.6,
    })
    met_rows = []
    for c in cells:
        met_rows.append(pd.DataFrame({
            "h3_index_res9": c, "date": dates, "timestamp": dates,
            "wind_speed_mps": rng.uniform(2, 18, n_days),
            "wind_direction_deg": rng.uniform(0, 360, n_days),
        }))
    met = pd.concat(met_rows, ignore_index=True)
    return WindHazardPipeline().run(met, grid)


_GOLD_DF: pd.DataFrame | None = None


def _gold_df() -> pd.DataFrame:
    """Cache the demo gold output across requests."""
    global _GOLD_DF
    if _GOLD_DF is None:
        _GOLD_DF = _build_demo_gold()
    return _GOLD_DF


# ---------------------------------------------------------------------------
# Reflex state + computed figures
# ---------------------------------------------------------------------------


class HazardState(rx.State):
    """Reactive state. ``selected_cell`` drives the time-series + components."""

    selected_cell: str = ""

    @rx.var
    def cells(self) -> list[str]:
        return _gold_df()["h3_index_res9"].unique().tolist()

    @rx.var
    def active_cell(self) -> str:
        return self.selected_cell or self.cells[0]

    @rx.var
    def map_figure(self):
        return choropleth(
            _gold_df(), value_col="hazard_index",
            title="Wind hazard index (mean per cell)",
            hover_cols=["confidence_score"],
        )

    @rx.var
    def ts_figure(self):
        return time_series(
            _gold_df(),
            value_cols="hazard_index",
            cell=self.active_cell,
            confidence_col="confidence_score",
            title=f"Cell {self.active_cell}: hazard_index + confidence",
        )

    @rx.var
    def components_figure(self):
        return component_breakdown(
            _gold_df(),
            component_cols=["dynamic_pressure_pa", "fatigue_damage", "anomaly_pa"],
            cell=self.active_cell,
            title=f"Cell {self.active_cell}: contribution breakdown",
        )

    @rx.var
    def dashboard_figure(self):
        return hazard_dashboard(
            _gold_df(),
            value_col="hazard_index",
            component_cols=["dynamic_pressure_pa", "fatigue_damage", "anomaly_pa"],
            cell=self.active_cell,
            confidence_col="confidence_score",
        )


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------


def index() -> rx.Component:
    return rx.vstack(
        rx.heading("Hazard Platform — interactive viz demo"),
        rx.text(
            "Pan / zoom / hover the map. Switch cells with the dropdown to "
            "update the time-series and component breakdown."
        ),
        rx.select(
            HazardState.cells,
            placeholder="Select an H3 cell",
            value=HazardState.active_cell,
            on_change=HazardState.set_selected_cell,
        ),
        rx.hstack(
            rx.plotly(data=HazardState.map_figure, width="50%"),
            rx.vstack(
                rx.plotly(data=HazardState.ts_figure, width="100%"),
                rx.plotly(data=HazardState.components_figure, width="100%"),
                width="50%",
            ),
            width="100%",
        ),
        spacing="4",
        padding="2em",
    )


def dashboard_page() -> rx.Component:
    """Single composite dashboard view (same payload as a static HTML export)."""
    return rx.vstack(
        rx.heading("Wind hazard dashboard"),
        rx.plotly(data=HazardState.dashboard_figure, width="100%", height="900px"),
        padding="2em",
    )


app = rx.App()
app.add_page(index, title="Hazard viz")
app.add_page(dashboard_page, route="/dashboard", title="Wind dashboard")
