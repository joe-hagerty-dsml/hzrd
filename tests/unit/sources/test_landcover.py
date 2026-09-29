"""Tests for the MRLC NLCD land-cover reader.

The decode is the risky part: MRLC serves land cover as a palette image, so
the pixel value is an index into a class list rather than the NLCD class code
itself. If that list ever shifts, every pixel is silently relabelled -- so
the reorder guard gets the most attention here, and the real-Rhode-Island
class checks the decode against physics rather than against itself.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from hazard_platform.sources import landcover as lc
from hazard_platform.sources.raster import RasterWindow

BOX = (-71.5, 41.5, -71.4, 41.6)

#: A box small enough that every pixel in it falls in ONE H3 cell at res 9
#: (edge ~174 m). BOX is 0.1 deg across, which spans several cells even at
#: res 5, so a fixture that means "one cell" must use this instead.
ONE_CELL_BOX = (-71.5, 41.5, -71.49995, 41.50005)


def _legend_palette() -> list[int]:
    """A palette in the canonical order, using confirmed legend colours."""
    palette = [255, 255, 255] + [0] * (256 * 3 - 3)
    for idx, cls in enumerate(lc.PALETTE_CLASS_ORDER, start=1):
        rgb = lc.NLCD_LEGEND_RGB[cls]
        if rgb is not None:
            palette[3 * idx: 3 * idx + 3] = list(rgb)
    return palette


def _window(indices: list[list[int]], *, box=BOX) -> RasterWindow:
    return RasterWindow(np.array(indices, dtype=np.uint8), *box)


def _index_of(cls: int) -> int:
    return lc.PALETTE_CLASS_ORDER.index(cls) + 1


def _tiff_bytes(indices: np.ndarray, palette: list[int]) -> bytes:
    img = Image.fromarray(indices.astype(np.uint8), mode="P")
    img.putpalette(palette)
    buf = io.BytesIO()
    img.save(buf, format="TIFF")
    return buf.getvalue()


@pytest.mark.unit
class TestPaletteGuard:
    def test_the_canonical_order_decodes_to_class_codes(self) -> None:
        window = _window([[_index_of(11), _index_of(41)], [_index_of(24), 0]])
        out = lc.decode_landcover(window, _legend_palette())
        assert out.tolist() == [[11, 41], [24, 0]]

    def test_a_reordered_palette_is_refused_not_decoded(self) -> None:
        """The defect this guard exists for.

        Shifting the palette by one entry is exactly what would happen if
        MRLC inserted a class. Every pixel would still decode to a valid
        NLCD code, so nothing downstream could notice.
        """
        palette = _legend_palette()
        shifted = palette[:3] + palette[6:] + [0, 0, 0]
        window = _window([[_index_of(41), _index_of(11)]])
        with pytest.raises(RuntimeError, match="palette order has changed"):
            lc.decode_landcover(window, shifted)

    def test_an_index_beyond_the_known_classes_is_refused(self) -> None:
        window = _window([[len(lc.PALETTE_CLASS_ORDER) + 1, 0]])
        with pytest.raises(RuntimeError, match=r"exceeds the .* known NLCD"):
            lc.decode_landcover(window, _legend_palette())

    def test_a_missing_palette_is_refused(self) -> None:
        with pytest.raises(RuntimeError, match="carried no palette"):
            lc.decode_landcover(_window([[1]]), None)

    def test_an_entirely_unverifiable_raster_is_refused(self) -> None:
        """A raster of only unconfirmed-colour classes leaves the decode
        unguarded, which must fail loudly rather than pass quietly."""
        unverified = _index_of(12)  # legend colour not confirmed
        assert lc.NLCD_LEGEND_RGB[12] is None
        with pytest.raises(RuntimeError, match="unguarded"):
            lc.decode_landcover(_window([[unverified]]), _legend_palette())

    def test_decode_is_by_index_not_by_colour(self) -> None:
        """NLCD gives classes 43 and 73 the same legend colour.

        A nearest-colour decode would collapse them; in New England that
        would mislabel a large share of the map as lichens. Two indices
        sharing one colour must still decode to their own classes.
        """
        palette = _legend_palette()
        collide = lc.NLCD_LEGEND_RGB[43]
        i43, i73 = _index_of(43), _index_of(73)
        palette[3 * i73: 3 * i73 + 3] = list(collide)
        out = lc.decode_landcover(_window([[i43, i73]]), palette)
        assert out.tolist() == [[43, 73]]

    def test_nodata_pixels_stay_nodata(self) -> None:
        out = lc.decode_landcover(_window([[0, _index_of(11)]]), _legend_palette())
        assert out[0, 0] == 0


@pytest.mark.unit
class TestPercentDecode:
    def test_values_pass_through_as_percent(self) -> None:
        out = lc.decode_percent(_window([[0, 45, 100]]))
        assert out.tolist() == [[0.0, 45.0, 100.0]]

    def test_declared_nodata_becomes_nan(self) -> None:
        out = lc.decode_percent(
            _window([[10, lc.IMPERVIOUS_NODATA]]), nodata=lc.IMPERVIOUS_NODATA,
        )
        assert out[0, 0] == 10.0
        assert np.isnan(out[0, 1])

    def test_an_unexplained_over_range_value_raises_rather_than_clipping(self) -> None:
        """Clipping 120 to 100 would invent a plausible number from an
        encoding this reader does not understand."""
        with pytest.raises(RuntimeError, match="above 100"):
            lc.decode_percent(_window([[120]]))


@pytest.mark.unit
class TestCellLandcover:
    def test_every_classified_pixel_is_counted_exactly_once(self) -> None:
        idx = np.full((8, 8), _index_of(41), dtype=np.uint8)
        idx[0, :] = 0
        df = lc.cell_landcover(_window(idx.tolist()), _legend_palette(), resolution=9)
        assert int(df["landcover_pixels"].sum()) == 56

    def test_group_fractions_sum_to_one(self) -> None:
        idx = np.array([[_index_of(41), _index_of(23)],
                        [_index_of(11), _index_of(81)]], dtype=np.uint8)
        df = lc.cell_landcover(
            _window(idx.tolist(), box=ONE_CELL_BOX), _legend_palette(), resolution=9,
        )
        cols = [f"{g}_fraction" for g in lc.CLASS_GROUPS]
        assert df[cols].sum(axis=1).sub(1.0).abs().max() < 1e-12

    def test_the_modal_class_wins_and_its_share_is_reported(self) -> None:
        idx = np.array([[_index_of(41)] * 3 + [_index_of(23)]], dtype=np.uint8)
        df = lc.cell_landcover(
            _window(idx.tolist(), box=ONE_CELL_BOX), _legend_palette(), resolution=9,
        )
        assert df.loc[0, "nlcd_class"] == 41
        assert df.loc[0, "nlcd_class_fraction"] == pytest.approx(0.75)

    def test_a_tie_breaks_toward_the_lower_class_code(self) -> None:
        """Otherwise the modal class depends on dict iteration order."""
        idx = np.array([[_index_of(82), _index_of(41)]], dtype=np.uint8)
        df = lc.cell_landcover(
            _window(idx.tolist(), box=ONE_CELL_BOX), _legend_palette(), resolution=9,
        )
        assert df.loc[0, "nlcd_class"] == 41

    def test_an_all_nodata_raster_returns_empty(self) -> None:
        df = lc.cell_landcover(_window([[0, 0]]), _legend_palette(), resolution=9)
        assert df.empty

    def test_percent_layers_average_over_classified_pixels(self) -> None:
        idx = np.array([[_index_of(41), _index_of(41)]], dtype=np.uint8)
        canopy = np.array([[60.0, 80.0]])
        df = lc.cell_landcover(
            _window(idx.tolist(), box=ONE_CELL_BOX), _legend_palette(),
            resolution=9, canopy=canopy,
        )
        assert df.loc[0, "canopy_cover_pct"] == pytest.approx(70.0)

    def test_nan_percent_pixels_are_skipped_not_treated_as_zero(self) -> None:
        idx = np.array([[_index_of(41), _index_of(41)]], dtype=np.uint8)
        imp = np.array([[40.0, np.nan]])
        df = lc.cell_landcover(
            _window(idx.tolist(), box=ONE_CELL_BOX), _legend_palette(),
            resolution=9, impervious=imp,
        )
        assert df.loc[0, "impervious_pct"] == pytest.approx(40.0)

    def test_a_cell_with_no_finite_percent_pixel_reports_nan(self) -> None:
        idx = np.array([[_index_of(41)]], dtype=np.uint8)
        df = lc.cell_landcover(
            _window(idx.tolist(), box=ONE_CELL_BOX), _legend_palette(),
            resolution=9, impervious=np.array([[np.nan]]),
        )
        assert np.isnan(df.loc[0, "impervious_pct"])

    def test_a_mismatched_percent_raster_is_refused(self) -> None:
        idx = np.array([[_index_of(41), _index_of(41)]], dtype=np.uint8)
        with pytest.raises(ValueError, match="does not match"):
            lc.cell_landcover(
                _window(idx.tolist(), box=ONE_CELL_BOX), _legend_palette(),
                resolution=9, canopy=np.array([[1.0]]),
            )

    @pytest.mark.parametrize("res", [-1, 16])
    def test_resolution_is_validated(self, res) -> None:
        with pytest.raises(ValueError, match="resolution out of range"):
            lc.cell_landcover(_window([[1]]), _legend_palette(), resolution=res)


@pytest.mark.unit
class TestFetch:
    def test_the_cache_is_read_without_touching_the_network(self, tmp_path) -> None:
        cache = tmp_path / "nlcd.tif"
        idx = np.full((4, 4), _index_of(41), dtype=np.uint8)
        cache.write_bytes(_tiff_bytes(idx, _legend_palette()))
        window, palette = lc.fetch_nlcd_raster(
            *BOX, size=(4, 4), cache_path=cache, url="http://127.0.0.1:9/never",
        )
        assert window.values.shape == (4, 4)
        assert lc.decode_landcover(window, palette)[0, 0] == 41

    def test_an_oversize_request_is_refused_before_the_network(self) -> None:
        with pytest.raises(ValueError, match="exceeds the WMS cap"):
            lc.fetch_nlcd_raster(*BOX, size=(9000, 9000))

    def test_a_service_exception_is_raised_not_parsed(self, tmp_path, monkeypatch) -> None:
        """A WMS reports failure as XML with HTTP 200, so the magic-byte
        check is the only thing standing between it and a crash deep in PIL."""
        class _Resp:
            def read(self) -> bytes:
                return b"<?xml version='1.0'?><ServiceExceptionReport/>"

            def __enter__(self): return self
            def __exit__(self, *a): return False

        monkeypatch.setattr(
            lc.urllib.request, "urlopen", lambda *a, **k: _Resp(),
        )
        with pytest.raises(RuntimeError, match="did not return a TIFF"):
            lc.fetch_nlcd_raster(*BOX, cache_path=tmp_path / "absent.tif")


@pytest.mark.unit
class TestAgainstTheRealRhodeIslandNLCD:
    """Validates the decode against physics, not against itself.

    NLCD defines its developed classes by impervious fraction, and canopy is
    an independent product. If the class decode were wrong, these
    relationships would not hold.
    """

    CACHE = Path("examples/demo_outputs/cache")
    BOX = (-71.95, 41.05, -71.05, 42.05)

    @pytest.fixture
    def layers(self):
        paths = {
            "lc": self.CACHE / "nlcd_landcover_ri.tif",
            "tcc": self.CACHE / "nlcd_canopy_ri.tif",
            "imp": self.CACHE / "nlcd_impervious_ri.tif",
        }
        if not all(p.exists() for p in paths.values()):
            pytest.skip("NLCD extracts not cached")
        window, palette = lc.fetch_nlcd_raster(
            *self.BOX, layer=lc.LANDCOVER_LAYER, cache_path=paths["lc"],
        )
        tcc, _ = lc.fetch_nlcd_raster(
            *self.BOX, layer=lc.CANOPY_LAYER, cache_path=paths["tcc"],
        )
        imp, _ = lc.fetch_nlcd_raster(
            *self.BOX, layer=lc.IMPERVIOUS_LAYER, cache_path=paths["imp"],
        )
        return window, palette, lc.decode_percent(tcc), lc.decode_percent(
            imp, nodata=lc.IMPERVIOUS_NODATA,
        )

    def test_impervious_rises_across_the_developed_gradient(self, layers) -> None:
        """NLCD's own class definitions: open space under 20 percent
        impervious, low 20-49, medium 50-79, high 80-100."""
        window, palette, _, imp = layers
        classes = lc.decode_landcover(window, palette)
        means = [float(np.nanmean(imp[classes == c])) for c in (21, 22, 23, 24)]
        assert means == sorted(means), f"not monotonic: {means}"
        assert means[0] < 20.0 < means[1] < 50.0 < means[2] < 80.0 < means[3]

    def test_canopy_is_high_over_forest_and_low_over_dense_urban(self, layers) -> None:
        window, palette, tcc, _ = layers
        classes = lc.decode_landcover(window, palette)
        forest = float(np.nanmean(tcc[np.isin(classes, (41, 42, 43))]))
        urban = float(np.nanmean(tcc[classes == 24]))
        assert forest > 60.0, f"forest canopy only {forest:.0f}%"
        assert urban < 20.0, f"dense-urban canopy {urban:.0f}%"

    def test_open_water_carries_neither_canopy_nor_pavement(self, layers) -> None:
        window, palette, tcc, imp = layers
        water = lc.decode_landcover(window, palette) == 11
        assert float(np.nanmean(tcc[water])) < 5.0
        assert float(np.nanmean(imp[water])) < 5.0

    def test_nearly_half_the_cells_have_no_majority_class(self, layers) -> None:
        """The finding that motivates reporting group fractions: a single
        modal class per cell is a lossy summary at res 8, where the modal
        share averages about 0.6.
        """
        window, palette, tcc, imp = layers
        df = lc.cell_landcover(
            window, palette, resolution=8, canopy=tcc, impervious=imp,
        )
        assert len(df) > 3000
        mixed = float((df["nlcd_class_fraction"] < 0.5).mean())
        assert 0.3 < mixed < 0.7, f"{mixed:.0%} of cells lack a majority class"
        assert df["nlcd_class_fraction"].mean() < 0.75


@pytest.mark.unit
class TestStaleCacheGuard:
    def test_a_cache_written_for_a_different_size_is_refused(self, tmp_path) -> None:
        """The gridMET cache-key defect, in raster form.

        The cache filename encodes neither bbox nor size, so without this
        check a 450x500 extract would be returned for a 900x1000 request and
        every pixel would be assigned to the wrong H3 cell.
        """
        cache = tmp_path / "nlcd.tif"
        idx = np.full((5, 4), _index_of(41), dtype=np.uint8)
        cache.write_bytes(_tiff_bytes(idx, _legend_palette()))
        with pytest.raises(RuntimeError, match="was written for a different"):
            lc.fetch_nlcd_raster(*BOX, size=(40, 50), cache_path=cache)

    def test_a_matching_cache_is_accepted(self, tmp_path) -> None:
        cache = tmp_path / "nlcd.tif"
        idx = np.full((5, 4), _index_of(41), dtype=np.uint8)
        cache.write_bytes(_tiff_bytes(idx, _legend_palette()))
        window, _ = lc.fetch_nlcd_raster(*BOX, size=(4, 5), cache_path=cache)
        assert window.values.shape == (5, 4)


@pytest.mark.unit
class TestStateRunnerWiring:
    def _sup(self) -> pd.DataFrame:
        return pd.DataFrame({
            "h3_index_res9": ["a", "b"],
            # Mock says grassland, which is nearly smooth.
            "nlcd_class": [71, 71],
            "canopy_cover_pct": [15.0, 15.0],
        })

    def _measured(self) -> pd.DataFrame:
        row = {
            "h3_index": "a", "nlcd_class": 42, "nlcd_class_fraction": 0.8,
            "landcover_pixels": 50, "canopy_cover_pct": 88.0,
            "impervious_pct": 3.0,
        }
        for group in lc.CLASS_GROUPS:
            row[f"{group}_fraction"] = 0.0
        row["forest_fraction"] = 0.8
        row["developed_fraction"] = 0.2
        return pd.DataFrame([row])

    def test_the_measured_class_replaces_the_mock_and_the_rest_survives(self) -> None:
        from hazard_platform.orchestration import state_runner as sr

        out = sr._apply_landcover_attributes(self._sup(), self._measured())
        assert out.loc[0, "nlcd_class"] == 42
        assert out.loc[1, "nlcd_class"] == 71, "mock must survive where unmeasured"

    def test_the_measured_class_changes_roughness_which_is_the_point(self) -> None:
        """z0 is why land cover matters: wind loading reads it directly and
        wind fatigue reads it the opposite way, so a wrong class moves two
        hazards in opposite directions. Grassland to evergreen forest is
        0.05 m to 1.1 m - a factor of 22.
        """
        from hazard_platform.orchestration import state_runner as sr

        out = sr._apply_landcover_attributes(self._sup(), self._measured())
        z0 = out["nlcd_class"].map(sr.NLCD_Z0_M)
        assert z0.loc[0] == pytest.approx(1.1)
        assert z0.loc[1] == pytest.approx(0.05)

    def test_measured_percentages_are_carried_for_the_hazard_builders(self) -> None:
        from hazard_platform.orchestration import state_runner as sr

        out = sr._apply_landcover_attributes(self._sup(), self._measured())
        assert out.loc[0, "nlcd_canopy_cover_pct"] == pytest.approx(88.0)
        assert out.loc[0, "nlcd_impervious_pct"] == pytest.approx(3.0)
        assert out.loc[0, "nlcd_forest_fraction"] == pytest.approx(0.8)
        # Unmeasured cells get NaN, not a zero that would read as bare ground.
        assert np.isnan(out.loc[1, "nlcd_canopy_cover_pct"])
        assert np.isnan(out.loc[1, "nlcd_forest_fraction"])

    def test_an_empty_layer_is_a_no_op(self) -> None:
        from hazard_platform.orchestration import state_runner as sr

        sup = self._sup()
        assert sr._apply_landcover_attributes(sup, pd.DataFrame()).equals(sup)
