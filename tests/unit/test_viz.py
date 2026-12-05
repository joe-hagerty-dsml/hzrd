"""Tests for visualization module."""

from __future__ import annotations

import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for testing

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from hazard_platform.viz.config import (
    VizConfig,
    apply_science_style,
    get_hazard_cmap,
    get_label,
    make_diverging_cmap,
)
from hazard_platform.viz.raster import RasterExporter
from hazard_platform.viz.scientific import ScientificPlotter
from hazard_platform.viz.spatial_maps import SpatialMapper
from hazard_platform.viz.vector_fields import VectorFieldPlotter
from hazard_platform.viz.three_d import ThreeDVisualizer


@pytest.fixture
def sample_hazard_df():
    """Small 3-cell, 30-day hazard output-like DataFrame."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-01-01", periods=30)
    cells = ["892a100d003ffff", "892a100d007ffff", "892a100d00bffff"]
    records = []
    for cell_idx, cell in enumerate(cells):
        for d in dates:
            records.append({
                "h3_index_res9": cell,
                "grid_cell_id": f"g4k_385_{1288 + cell_idx}",
                "date": d.date(),
                "centroid_lat": 41.7 + cell_idx * 0.05,
                "centroid_lon": -71.4 + cell_idx * 0.05,
                "hazard_index": rng.uniform(0.1, 0.9),
                "wind_speed_mps": rng.uniform(2, 20),
                "wind_direction_deg": rng.uniform(0, 360),
                "temperature_mean_c": 10 + rng.uniform(-5, 15),
                "saturation_ratio": rng.uniform(0.2, 0.8),
                "corrosion_hazard_index": rng.uniform(0.1, 0.9),
                "thermal_hazard_index": rng.uniform(0.1, 0.9),
                "time_of_wetness": rng.uniform(0, 1),
                "chloride_loading": rng.uniform(1, 50),
                "sulfur_loading": rng.uniform(0.5, 20),
                "marine_chloride_loading": rng.uniform(1, 60),
                "diurnal_temperature_range": rng.uniform(3, 15),
                "heating_degree_support": rng.uniform(0, 20),
                "cooling_degree_support": rng.uniform(0, 10),
            })
    return pd.DataFrame(records)


class TestVizConfig:
    def test_defaults(self):
        cfg = VizConfig()
        assert cfg.figure_dpi == 150
        assert cfg.animation_fps == 4

    def test_hazard_cmap(self):
        for ht in ("wind", "soil", "corrosion", "thermal"):
            cmap = get_hazard_cmap(ht)
            assert cmap is not None

    def test_diverging_cmap(self):
        cmap = make_diverging_cmap("wind")
        assert cmap is not None

    def test_get_label(self):
        assert "°C" in get_label("temperature_c")
        assert get_label("unknown_column") == "Unknown Column"

    def test_apply_style(self):
        apply_science_style()  # should not raise


class TestScientificPlotter:
    def test_time_series(self, sample_hazard_df):
        plotter = ScientificPlotter("wind")
        fig = plotter.time_series(
            sample_hazard_df, value_cols=["hazard_index"],
            cell="892a100d003ffff",
        )
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_distribution(self, sample_hazard_df):
        plotter = ScientificPlotter("soil")
        fig = plotter.distribution(sample_hazard_df, "saturation_ratio")
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_exceedance(self, sample_hazard_df):
        plotter = ScientificPlotter("corrosion")
        fig = plotter.hazard_exceedance(sample_hazard_df, "corrosion_hazard_index")
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_correlation_matrix(self, sample_hazard_df):
        plotter = ScientificPlotter("wind")
        fig = plotter.correlation_matrix(
            sample_hazard_df,
            cols=["hazard_index", "wind_speed_mps", "temperature_mean_c"],
        )
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_seasonal_box(self, sample_hazard_df):
        plotter = ScientificPlotter("thermal")
        fig = plotter.seasonal_box(sample_hazard_df, value_col="thermal_hazard_index")
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_monthly_climatology(self, sample_hazard_df):
        plotter = ScientificPlotter("thermal")
        fig = plotter.monthly_climatology_bar(sample_hazard_df, value_col="thermal_hazard_index")
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_save_to_file(self, sample_hazard_df):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test_plot.png"
            plotter = ScientificPlotter("wind")
            plotter.distribution(sample_hazard_df, "hazard_index", save_path=path)
            assert path.exists()
            assert path.stat().st_size > 0


class TestSpatialMapper:
    def test_matplotlib_hex_map(self, sample_hazard_df):
        mapper = SpatialMapper("wind")
        fig = mapper.matplotlib_hex_map(sample_hazard_df, "hazard_index")
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_grid_cell_map(self, sample_hazard_df):
        mapper = SpatialMapper("corrosion")
        fig = mapper.grid_cell_map(sample_hazard_df, "corrosion_hazard_index")
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_folium_map(self, sample_hazard_df):
        mapper = SpatialMapper("soil")
        # Deprecated in favor of the GPU path, but still supported.
        with pytest.warns(DeprecationWarning, match="does not scale"):
            m = mapper.folium_hex_map(sample_hazard_df, "saturation_ratio")
        assert m is not None  # folium.Map


class TestVectorFieldPlotter:
    def test_quiver(self, sample_hazard_df):
        plotter = VectorFieldPlotter()
        fig = plotter.quiver_map(sample_hazard_df)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_wind_rose(self, sample_hazard_df):
        plotter = VectorFieldPlotter()
        fig = plotter.wind_rose(sample_hazard_df)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_streamlines(self):
        # Need a wider spatial spread for cubic interpolation
        rng = np.random.default_rng(42)
        n = 50
        df = pd.DataFrame({
            "h3_index_res9": [f"cell_{i}" for i in range(n)],
            "centroid_lat": rng.uniform(41.2, 42.0, n),
            "centroid_lon": rng.uniform(-71.9, -71.1, n),
            "wind_speed_mps": rng.uniform(2, 20, n),
            "wind_direction_deg": rng.uniform(180, 270, n),
        })
        plotter = VectorFieldPlotter()
        fig = plotter.streamline_plot(df, n_grid=10)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


class TestThreeDVisualizer:
    def test_surface_plot(self):
        # Need well-distributed points for cubic interpolation
        rng = np.random.default_rng(42)
        n = 30
        df = pd.DataFrame({
            "h3_index_res9": [f"cell_{i}" for i in range(n)],
            "centroid_lat": rng.uniform(41.2, 42.0, n),
            "centroid_lon": rng.uniform(-71.9, -71.1, n),
            "hazard_index": rng.uniform(0.1, 0.9, n),
        })
        viz = ThreeDVisualizer("wind")
        fig = viz.surface_plot(df, "hazard_index", n_grid=10)
        assert fig is not None

    def test_scatter_3d(self, sample_hazard_df):
        viz = ThreeDVisualizer("thermal")
        fig = viz.scatter_3d(sample_hazard_df, "thermal_hazard_index")
        assert fig is not None


class TestRasterExporter:
    def test_idw_interpolation(self):
        lons = np.array([-71.4, -71.3, -71.2, -71.35, -71.25])
        lats = np.array([41.7, 41.75, 41.8, 41.72, 41.78])
        values = np.array([0.5, 0.7, 0.3, 0.6, 0.4])
        exporter = RasterExporter("wind")
        LON, LAT, Z = exporter.idw_interpolate(lons, lats, values, n_grid=20)
        assert LON.shape == (20, 20)
        assert not np.any(np.isnan(Z))

    def test_kriging_interpolation(self):
        lons = np.array([-71.4, -71.3, -71.2, -71.35, -71.25])
        lats = np.array([41.7, 41.75, 41.8, 41.72, 41.78])
        values = np.array([0.5, 0.7, 0.3, 0.6, 0.4])
        exporter = RasterExporter("soil")
        LON, LAT, Z = exporter.kriging_interpolate(lons, lats, values, n_grid=20)
        assert LON.shape == (20, 20)

    def test_raster_map(self, sample_hazard_df):
        exporter = RasterExporter("corrosion")
        fig = exporter.raster_map(sample_hazard_df, "corrosion_hazard_index", method="idw", n_grid=20)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_export_array(self, sample_hazard_df):
        exporter = RasterExporter("thermal")
        result = exporter.export_array(sample_hazard_df, "thermal_hazard_index", n_grid=20)
        assert "values" in result
        assert "transform_params" in result
        assert result["values"].shape == (20, 20)
        assert result["transform_params"]["crs"] == "EPSG:4326"


class TestPlatHexMaps:
    """The GPU path. Rendering is asserted on the emitted document, not in a browser."""

    def test_frame_is_built_from_the_gold_columns(self, sample_hazard_df):
        pytest.importorskip("plat")
        from hazard_platform.viz.plat_maps import frame_from_hazard

        frame = frame_from_hazard(sample_hazard_df, "saturation_ratio")
        assert len(frame) > 0
        assert frame.values.dtype == float

    def test_missing_columns_are_named(self, sample_hazard_df):
        pytest.importorskip("plat")
        from hazard_platform.viz.plat_maps import frame_from_hazard

        with pytest.raises(KeyError, match="cell column"):
            frame_from_hazard(sample_hazard_df, "saturation_ratio", cell_col="nope")
        with pytest.raises(KeyError, match="value column"):
            frame_from_hazard(sample_hazard_df, "not_a_column")

    def test_map_renders_without_dom_nodes(self, sample_hazard_df):
        pytest.importorskip("plat")
        from hazard_platform.viz.plat_maps import hex_map

        html = hex_map(sample_hazard_df, "saturation_ratio", unit="ratio").to_html()
        assert html.startswith("<!doctype html>")
        assert html.count("<path") == 0 and html.count("L.polygon") == 0

    def test_fixed_domain_is_respected(self, sample_hazard_df):
        pytest.importorskip("plat")
        from hazard_platform.viz.plat_maps import hex_map

        m = hex_map(sample_hazard_df, "saturation_ratio", domain=(0.0, 1.0))
        assert m.layers[0].scale.domain == (0.0, 1.0)

    def test_gpu_page_is_far_lighter_than_the_leaflet_page(self, sample_hazard_df):
        pytest.importorskip("plat")
        pytest.importorskip("folium")
        from hazard_platform.viz.plat_maps import hex_map
        from hazard_platform.viz.spatial_maps import SpatialMapper

        gpu = hex_map(sample_hazard_df, "saturation_ratio").to_html()
        with pytest.warns(DeprecationWarning, match="does not scale"):
            leaflet = SpatialMapper("soil").folium_hex_map(
                sample_hazard_df, "saturation_ratio"
            )
        assert len(leaflet.get_root().render()) > len(gpu)

    def test_the_leaflet_path_warns_but_still_works(self, sample_hazard_df):
        """Deprecated, not removed: a small notebook map has no reason to change."""
        from hazard_platform.viz.spatial_maps import SpatialMapper

        with pytest.warns(DeprecationWarning):
            m = SpatialMapper("soil").folium_hex_map(sample_hazard_df, "saturation_ratio")
        assert m is not None


class TestPlatNetworkMap:
    @staticmethod
    def _network():
        import numpy as np
        import pandas as pd

        rng = np.random.default_rng(0)
        poles = pd.DataFrame({
            "latitude": 41.8 + rng.normal(0, 0.02, 60),
            "longitude": -71.4 + rng.normal(0, 0.02, 60),
            "hazard_index": rng.random(60),
        })
        spans = pd.DataFrame({
            "from_lat": poles.latitude[:-1].to_numpy(),
            "from_lon": poles.longitude[:-1].to_numpy(),
            "to_lat": poles.latitude[1:].to_numpy(),
            "to_lon": poles.longitude[1:].to_numpy(),
        })
        subs = pd.DataFrame({"latitude": [41.80], "longitude": [-71.41]})
        return poles, spans, subs

    def test_layers_are_named_per_asset_class(self):
        pytest.importorskip("plat")
        from hazard_platform.viz.plat_maps import network_map

        poles, spans, subs = self._network()
        m = network_map(poles, spans, subs, hazard_col="hazard_index")
        names = [layer["name"] for layer in m.summary()["layers"]]
        assert names == ["Conductors", "Hazard index", "Substations"]

    def test_poles_fall_back_to_a_categorical_hue_without_a_hazard_column(self):
        pytest.importorskip("plat")
        from hazard_platform.viz.plat_maps import network_map

        poles, spans, _ = self._network()
        m = network_map(poles, spans)
        assert [layer["name"] for layer in m.summary()["layers"]] == ["Conductors", "Poles"]

    def test_geometry_column_is_accepted(self):
        pytest.importorskip("plat")
        import pandas as pd

        from hazard_platform.viz.plat_maps import network_map

        poles, _, _ = self._network()
        geo = pd.DataFrame({"geometry": [[(-71.4, 41.8), (-71.39, 41.81)]]})
        assert len(network_map(poles, geo).layers) == 2

    def test_unusable_conductor_table_names_what_it_wanted(self):
        pytest.importorskip("plat")
        import pandas as pd

        from hazard_platform.viz.plat_maps import network_map

        poles, _, _ = self._network()
        with pytest.raises(KeyError, match="from_lat"):
            network_map(poles, pd.DataFrame({"x": [1]}))
