"""Tests for the dashboard's 3D terrain section.

Two things it has to get right that are invisible when wrong.

**The resolution reconciliation.** The gold frames carry a column named
``h3_index_res9`` whose values are res-**8** cells, which
``real_support.grid_resolution`` had already documented: "every builder renames
its index column to ``h3_index_res9`` whatever the actual resolution is". A
merge on disjoint keys is an empty frame, not an error, so a section that
joined naively would render a panel saying "no terrain" on a domain with 46 427
measured cells.

**Per-hazard treatment.** Flood and soil get the hydrographic classes because
water arriving and standing is what they are about; wind gets exposure classes
because a stream has nothing to do with a gust. Giving them all the same panel
would imply a relevance that is not there.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

h3 = pytest.importorskip("h3")
pytest.importorskip("plotly")

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples"))

overlays = pytest.importorskip("terrain_overlays")


@dataclass(frozen=True)
class _Spec:
    """Minimal stand-in for ``generate_all_hazards.HazardSpec``."""

    key: str
    label: str
    index_col: str
    color_scale: str = "Blues"


def _gold(resolution: int = 8, n_cells: int = 120, days: int = 5) -> pd.DataFrame:
    """A gold frame with the mislabelled column name the real ones use.

    Deliberately over 50 cells: ``_consistency_note`` refuses to report a
    correlation on fewer, because a correlation on 40 points is noise with a
    number attached.
    """
    origin = h3.latlng_to_cell(41.6, -71.5, resolution)
    cells = sorted(h3.grid_disk(origin, 7))[:n_cells]
    rng = np.random.default_rng(3)
    rows = []
    for day in range(days):
        rows.append(pd.DataFrame({
            "h3_index_res9": cells,          # named res9, holds `resolution`
            "date": pd.Timestamp("2019-01-01") + pd.Timedelta(days=day),
            "flood_hazard_index": rng.uniform(0.0, 1.0, len(cells)),
        }))
    return pd.concat(rows, ignore_index=True)


def _terrain(resolution: int = 9, around: int = 24) -> pd.DataFrame:
    """A terrain frame at a FINER resolution than the gold, as the real one is."""
    origin = h3.latlng_to_cell(41.6, -71.5, resolution)
    cells = sorted(h3.grid_disk(origin, around))
    rng = np.random.default_rng(5)
    return pd.DataFrame({
        "h3_index": cells,
        "elevation_m": rng.uniform(0.0, 240.0, len(cells)),
        "land_pixels": rng.integers(200, 3000, len(cells)).astype(float),
        "shelter_sx_deg": rng.uniform(-4.0, 8.0, len(cells)),
        "sky_view_factor": rng.uniform(0.90, 1.0, len(cells)),
        "hand_m": rng.uniform(0.0, 60.0, len(cells)),
        "twi": rng.uniform(6.0, 15.0, len(cells)),
    })


def _hydrography(terrain: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = len(terrain)
    return pd.DataFrame({
        "h3_index": terrain["h3_index"],
        "tidal_coast_fraction": rng.uniform(0.0, 1.0, n),
        "great_lake_coast_fraction": np.zeros(n),
        "inland_lake_coast_fraction": rng.uniform(0.0, 0.5, n),
        "stream_fraction": rng.uniform(0.0, 0.4, n),
        "wetland_fraction": rng.uniform(0.0, 1.0, n),
        "open_water_fraction": rng.uniform(0.0, 0.4, n),
        "land_pixels": terrain["land_pixels"],
    })


def _row(*figures) -> str:
    return "".join(f"<fig n={len(f.data)}>" for f in figures if f is not None)


def _figure_titles(spec, **kwargs) -> list[str]:
    """The figures a section emits, by title."""
    caught: list[str] = []

    def row(*figures) -> str:
        caught.extend(
            (f.layout.title.text or "") for f in figures if f is not None
        )
        return ""

    terrain = kwargs.pop("terrain", None)
    if terrain is None:
        terrain = _terrain()
    overlays.terrain_section(
        spec, _gold(), terrain, _hydrography(terrain), row_html=row, **kwargs
    )
    return caught


@pytest.mark.unit
class TestResolutionMismatchIsHandled:
    def test_a_res8_gold_joins_a_res9_terrain(self) -> None:
        """A naive merge on cell id matches zero rows and reports an empty
        frame rather than an error, so this is the test that the section is
        wired at all."""
        terrain = _terrain()
        frame = overlays._cell_frame(
            _gold(resolution=8), "flood_hazard_index", terrain,
        )
        assert not frame.empty
        assert h3.get_resolution(str(frame["h3_index"].iloc[0])) == 8
        assert frame["elevation_m"].notna().any()

    def test_a_truly_disjoint_domain_says_so_rather_than_rendering_empty(
        self,
    ) -> None:
        # Relabel the terrain onto California: a disk big enough to cover the
        # whole frame, since grid_disk(k) grows as 3k(k+1)+1 and a smaller k
        # would not have enough cells to assign.
        far = _terrain().copy()
        origin = h3.latlng_to_cell(34.0, -118.0, 9)
        elsewhere = sorted(h3.grid_disk(origin, 26))
        assert len(elsewhere) >= len(far), "pick a larger disk"
        far["h3_index"] = elsewhere[: len(far)]
        html = overlays.terrain_section(
            _Spec("flood", "Flood", "flood_hazard_index"),
            _gold(), far, pd.DataFrame(), row_html=_row,
        )
        assert "share no cells" in html

    def test_the_columns_the_overlays_need_are_carried_through(self) -> None:
        """A hand-kept column list had already dropped ``sky_view_factor``, so
        the open-horizon exposure class could never be drawn and nothing said
        why."""
        frame = overlays._cell_frame(
            _gold(), "flood_hazard_index", _terrain(),
        )
        from hazard_platform.viz import terrain_3d as t3

        for column, _, _ in t3._EXPOSURE_RULES.values():
            assert column in frame.columns, column


@pytest.mark.unit
class TestPerHazardTreatment:
    def test_flood_gets_hydrography_and_not_exposure(self) -> None:
        terrain = _terrain()
        html = overlays.terrain_section(
            _Spec("flood", "Flood Support", "flood_hazard_index"),
            _gold(), terrain, _hydrography(terrain), row_html=_row,
        )
        assert "Tidal shore" in html
        assert "Wetland" in html
        assert "Exposed (" not in html
        assert "full hydrographic treatment" in html

    def test_wind_gets_exposure_and_not_hydrography(self) -> None:
        """A stream has nothing to do with a gust, and drawing one on the wind
        panel would imply it did."""
        terrain = _terrain()
        html = overlays.terrain_section(
            _Spec("wind", "Wind", "flood_hazard_index"),
            _gold(), terrain, _hydrography(terrain), row_html=_row,
        )
        assert "Tidal shore" not in html
        assert "Exposed (" in html
        assert "exposure and shelter are terrain properties" in html

    def test_an_unlisted_hazard_gets_the_drape_alone(self) -> None:
        terrain = _terrain()
        html = overlays.terrain_section(
            _Spec("corrosion", "Corrosion", "flood_hazard_index"),
            _gold(), terrain, _hydrography(terrain), row_html=_row,
        )
        assert "Tidal shore" not in html
        assert "Exposed (" not in html
        assert "terrain drape alone" in html

    def test_flood_gets_the_flat_companion_map_too(self) -> None:
        """Identified by title, not counted. A bare ``count("<fig")`` broke the
        moment the terrain-parameter map was added, and a count cannot say
        WHICH figure went missing."""
        titles = _figure_titles(_Spec("flood", "Flood", "flood_hazard_index"))
        assert any("draped over the 3DEP DEM" in t for t in titles)
        assert any("Hydrography" in t for t in titles)
        assert any("Elevation (DEM)" in t for t in titles)

    def test_a_terrain_only_hazard_gets_no_hydrography_map(self) -> None:
        titles = _figure_titles(_Spec("wind", "Wind", "flood_hazard_index"))
        assert any("draped over the 3DEP DEM" in t for t in titles)
        assert any("Elevation (DEM)" in t for t in titles)
        assert not any("Hydrography" in t for t in titles)


@pytest.mark.unit
class TestTheCaptionIsHonest:
    def test_the_consistency_note_is_not_presented_as_validation(self) -> None:
        """The index is built partly from slope and a synthesised wetness
        proxy, so agreeing with the measured terrain is agreeing with its own
        inputs. Saying otherwise would be the most tempting overclaim here."""
        terrain = _terrain()
        html = overlays.terrain_section(
            _Spec("flood", "Flood", "flood_hazard_index"),
            _gold(), terrain, _hydrography(terrain), row_html=_row,
        )
        assert "consistency" in html
        assert "not as validation" in html
        assert "did <b>not</b> earn" in html

    def test_the_legend_lists_only_the_classes_actually_drawn(self) -> None:
        """Rhode Island has no Great Lake, and listing one sends the reader
        hunting for a trace that was correctly omitted."""
        terrain = _terrain()
        html = overlays.terrain_section(
            _Spec("flood", "Flood", "flood_hazard_index"),
            _gold(), terrain, _hydrography(terrain), row_html=_row,
        )
        assert "Great-lake shore" not in html

    def test_the_exaggeration_is_disclosed_in_the_prose(self) -> None:
        terrain = _terrain()
        html = overlays.terrain_section(
            _Spec("flood", "Flood", "flood_hazard_index"),
            _gold(), terrain, pd.DataFrame(), row_html=_row,
        )
        assert "exaggerated" in html
        assert "0.35" in html  # the true-scale grade, so the reason is given

    def test_height_versus_colour_is_stated_explicitly(self) -> None:
        terrain = _terrain()
        html = overlays.terrain_section(
            _Spec("flood", "Flood", "flood_hazard_index"),
            _gold(), terrain, pd.DataFrame(), row_html=_row,
        )
        assert "Height is elevation" in html


def _surveyed() -> dict[str, dict]:
    """Two themes, placed inside the fixture terrain's own box."""
    ring = [[-71.46, 41.62], [-71.44, 41.62], [-71.44, 41.64], [-71.46, 41.62]]
    return {
        "ocean": {
            "type": "FeatureCollection",
            "features": [{
                "geometry": {"type": "Polygon", "coordinates": [ring]},
                "properties": {"GNIS_Name": "Narragansett Bay"},
            }],
        },
        "rivers": {
            "type": "FeatureCollection",
            "features": [{
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-71.46, 41.62], [-71.44, 41.64]],
                },
                "properties": {"GNIS_Name": "Example Brook"},
            }],
        },
    }


@pytest.mark.unit
class TestSurveyedWaterReachesBothViews:
    """The surveyed hydrography was on the flat companion map only, which is
    not where a flood reader looks first."""

    @staticmethod
    def _figures(key: str) -> list:
        caught: list = []

        def row(*figures) -> str:
            caught.extend(f for f in figures if f is not None)
            return ""

        terrain = _terrain()
        overlays.terrain_section(
            _Spec(key, key.title(), "flood_hazard_index"),
            _gold(), terrain, _hydrography(terrain), row_html=row,
            surveyed=_surveyed(),
        )
        return caught

    def test_the_3d_drape_carries_the_surveyed_water(self) -> None:
        drape = self._figures("flood")[0]
        drawn = {t.name for t in drape.data if t.name}
        assert any("Ocean" in n for n in drawn), drawn
        assert any("Rivers" in n for n in drawn), drawn

    def test_they_are_drawn_in_3d_on_the_drape(self) -> None:
        """A Scattermapbox trace added to a 3D figure renders nothing at all
        and raises no error."""
        drape = self._figures("flood")[0]
        water = [t for t in drape.data if t.name and "Ocean" in t.name]
        assert [type(t).__name__ for t in water] == ["Scatter3d"]

    def test_a_non_water_hazard_gets_no_surveyed_water(self) -> None:
        """Drawing a lake on the wind panel would imply it mattered there."""
        drape = self._figures("wind")[0]
        assert not any(
            t.name and "Ocean" in t.name for t in drape.data
        )
