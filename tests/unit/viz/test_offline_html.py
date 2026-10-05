"""Tests that a generated page needs no network at render time.

Every dashboard page loaded plotly from ``cdn.plot.ly``, MathJax from
``cdn.jsdelivr.net``, and basemap raster tiles from CARTO. Wherever those hosts
are blocked the result is not a degraded page but a **blank** one, because
plotly is the renderer - losing it loses every figure on the page.

The failure is also invisible until it happens: a ``<script src>`` in a
template looks fine in review and in any environment with network access. So
the guard is a test rather than a convention.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("plotly")

from hazard_platform.viz import offline as O


@pytest.mark.unit
class TestBundledPlotly:
    def test_the_bundle_is_real_plotly_and_not_a_stub(self) -> None:
        js = O.bundled_plotly_js()
        assert len(js) > 1_000_000, "suspiciously small for plotly.js"
        assert "Plotly" in js

    def test_the_bundle_comes_from_the_installed_wheel(self) -> None:
        """Which is the point, and it was a MAJOR version out before.

        plotly.py 6.6.0 ships plotly.js **3.4.0**; the pages were pinning
        plotly.js **2.35.2** from the CDN. So the JSON was being written by a
        library whose renderer is a major version newer than the one asked to
        read it. Reading the script out of the installed package makes that
        mismatch impossible rather than merely unlikely.

        Asserted by provenance rather than by parsing a version out of 4.8 MB
        of minified JS - plotly.js is versioned independently of plotly.py, so
        there is no major number to compare.
        """
        import plotly

        bundled = (
            Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
        )
        assert bundled.exists()
        assert O.bundled_plotly_js() == bundled.read_text(encoding="utf-8")

    def test_the_bundle_is_cached_not_reread(self) -> None:
        """It is nearly 5 MB and a dashboard embeds it once per page."""
        assert O.bundled_plotly_js() is O.bundled_plotly_js()

    def test_the_offline_tag_carries_the_script_inline(self) -> None:
        """No ``src`` ATTRIBUTE on the tag. Not "no occurrence of ``src=``" -
        that substring appears inside 4.8 MB of minified JS that manipulates
        DOM attributes, and asserting on it passes or fails for reasons that
        have nothing to do with this.
        """
        tag = O.plotly_script_tag()
        assert tag.startswith("<script>"), "the opening tag carries attributes"
        assert tag.endswith("</script>")
        assert len(tag) > 1_000_000

    def test_the_cdn_tag_is_available_but_warns(self, caplog) -> None:
        """Still reachable for a small standalone figure where page weight
        matters more - but it should not be chosen silently."""
        with caplog.at_level("WARNING"):
            tag = O.plotly_script_tag(offline=False)
        assert "cdn.plot.ly" in tag
        assert any("blank" in r.message for r in caplog.records)


@pytest.mark.unit
class TestTheBasemapNeedsNoTiles:
    def test_the_offline_style_is_the_blank_ground(self) -> None:
        """Every other style in the mapbox family fetches raster tiles per pan
        and zoom, and there is no offline equivalent."""
        assert O.OFFLINE_BASEMAP == "white-bg"

    def test_an_outline_layer_is_built_from_a_geometry(self) -> None:
        """With no basemap there is no coastline under the markers, so the
        boundary has to be drawn or the reader sees points in empty space."""
        shapely = pytest.importorskip("shapely.geometry")
        box = shapely.box(-71.9, 41.1, -71.1, 42.0)
        layers = O.state_outline_layer(box)
        assert len(layers) == 1
        assert layers[0]["type"] == "line"
        assert layers[0]["source"]["geometry"]["type"] == "Polygon"

    def test_no_geometry_gives_no_layer_rather_than_a_broken_one(self) -> None:
        assert O.state_outline_layer(None) == []

    def test_a_geojson_mapping_works_as_well_as_a_shapely_shape(self) -> None:
        mapping = {
            "type": "Polygon",
            "coordinates": [[[-71.9, 41.1], [-71.1, 41.1],
                             [-71.1, 42.0], [-71.9, 42.0], [-71.9, 41.1]]],
        }
        layers = O.state_outline_layer(mapping)
        assert layers[0]["source"]["geometry"] == mapping

    def test_the_layout_helper_requests_nothing(self) -> None:
        layout = O.offline_mapbox_layout(
            center_lon=-71.5, center_lat=41.6, zoom=7.4,
        )
        assert layout["style"] == O.OFFLINE_BASEMAP


@pytest.mark.unit
class TestSelfContainedGuard:
    def test_a_cdn_script_is_caught(self) -> None:
        html = '<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>'
        with pytest.raises(AssertionError, match=r"cdn\.plot\.ly"):
            O.assert_self_contained(html)

    def test_any_fetching_attribute_is_caught(self) -> None:
        for host in (
            "cdn.plot.ly", "cdn.jsdelivr.net", "unpkg.com",
            "cdnjs.cloudflare.com", "basemaps.cartocdn.com",
            "api.mapbox.com", "tile.openstreetmap.org",
        ):
            with pytest.raises(AssertionError, match=host.replace(".", r"\.")):
                O.assert_self_contained(f'<img src="https://{host}/x.png">')

    def test_a_hostname_inside_an_inline_script_is_not_a_request(self) -> None:
        """The flaw the first version of this guard had, and it failed on a
        page that fetched nothing.

        The bundled plotly.js is 4.8 MB and contains ``api.mapbox.com``,
        ``basemaps.cartocdn.com`` and ``tile.openstreetmap.org`` inside its
        built-in style table - strings it uses only if a figure asks for a
        tiled style. Grepping the page for hostnames is not the same question
        as what the page requests.
        """
        html = (
            "<script>var styles={mapbox:'https://api.mapbox.com/v4/',"
            "osm:'https://tile.openstreetmap.org/'};</script>"
            "<body>ok</body>"
        )
        O.assert_self_contained(html)
        assert O.external_requests(html)["urls"] == []

    def test_the_real_bundle_passes_its_own_guard(self) -> None:
        """The end-to-end version: an inlined plotly tag must not trip it."""
        O.assert_self_contained(
            f"<html><head>{O.plotly_script_tag()}</head><body>x</body></html>",
        )

    def test_a_tiled_map_style_is_caught(self) -> None:
        with pytest.raises(AssertionError, match="carto-positron"):
            O.assert_self_contained('{"mapbox":{"style":"carto-positron"}}')

    def test_the_tileless_style_passes(self) -> None:
        O.assert_self_contained('{"mapbox":{"style":"white-bg"}}')

    def test_a_tiled_style_inside_a_TEMPLATE_is_not_a_request(self) -> None:
        """plotly's default template sets ``mapbox.style = "light"``, which is
        tiled. It is inert for a figure with no mapbox subplot and overridden
        by one that sets its own style - so a template default is not a
        request, and treating it as one flagged a clean page."""
        html = (
            '{"layout":{"template":{"layout":{"mapbox":{"style":"light"}}},'
            '"mapbox":{"style":"white-bg","zoom":7}}}'
        )
        assert O.external_requests(html)["tiled_styles"] == []
        O.assert_self_contained(html)

    def test_a_tiled_style_outside_the_template_is_still_caught(self) -> None:
        html = (
            '{"layout":{"template":{"layout":{"mapbox":{"style":"light"}}},'
            '"mapbox":{"style":"open-street-map","zoom":7}}}'
        )
        with pytest.raises(AssertionError, match="open-street-map"):
            O.assert_self_contained(html)

    def test_an_unterminated_template_does_not_truncate_the_scan(self) -> None:
        """Returning the text unchanged is safer than dropping the half that
        holds the real layout."""
        html = '{"template":{"layout":{"mapbox":{"style":"light"'
        assert "mapbox" in O._strip_templates(html)

    def test_a_self_contained_page_passes(self) -> None:
        O.assert_self_contained(
            "<html><script>/* inline */</script><body>ok</body></html>",
        )

    def test_a_host_can_be_allowed_deliberately(self) -> None:
        """MathJax is optional by construction - without it a formula renders
        as its own LaTeX source, which is readable. Plotly cannot be optional
        the same way, so the allowance has to be explicit per host."""
        html = "<script src='https://cdn.jsdelivr.net/npm/mathjax@3/x.js'></script>"
        O.assert_self_contained(html, allow=("cdn.jsdelivr.net",))
        with pytest.raises(AssertionError):
            O.assert_self_contained(html)

    def test_it_reads_a_path_as_well_as_a_string(self, tmp_path: Path) -> None:
        page = tmp_path / "page.html"
        page.write_text("<html><body>fine</body></html>")
        O.assert_self_contained(page)


@pytest.mark.unit
class TestGeneratedFiguresAreSelfContained:
    def test_the_hydrography_map_requests_no_tiles(self) -> None:
        import numpy as np
        import pandas as pd

        h3 = pytest.importorskip("h3")
        from hazard_platform.viz import terrain_3d as t3

        origin = h3.latlng_to_cell(41.6, -71.5, 9)
        cells = sorted(h3.grid_disk(origin, 5))
        centres = [h3.cell_to_latlng(c) for c in cells]
        rng = np.random.default_rng(3)
        frame = pd.DataFrame({
            "h3_index": cells,
            "centroid_lat": [p[0] for p in centres],
            "centroid_lon": [p[1] for p in centres],
        })
        hydrography = pd.DataFrame({
            "h3_index": cells,
            "wetland_fraction": rng.uniform(0.0, 1.0, len(cells)),
        })
        figure = t3.hydrography_map(frame, hydrography)
        assert figure.layout.mapbox.style == O.OFFLINE_BASEMAP
        O.assert_self_contained(
            figure.to_html(full_html=True, include_plotlyjs=False),
        )
