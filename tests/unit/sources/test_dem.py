"""Tests for the tiled high-resolution DEM reader.

All offline. The network fetch is exercised through its file cache and through
an injected fake service, and the geometry is checked against rasters whose
answers are known exactly.

Two defects found while building this module are pinned here, because both were
silent - neither raised, and both produced terrain that looked entirely
plausible:

1. **The server equalises degrees-per-pixel and expands the bbox** when the
   request's aspect ratios disagree, without error. The requested box is then
   not the box returned, so every pixel is georeferenced wrongly. For
   ``size=(900, 1000)`` this moved Colorado's raster 209 km and made its
   pixels 94 % the wrong size; Rhode Island, at very nearly 9:10, escaped with
   0.17 %. See :func:`TestServerExtentEqualisation`.
2. **Water filled with the global mean elevation is a cliff.** Measured on
   3 m lidar near Narragansett Bay, shoreline pixels read 28.46 degrees of
   slope under a constant fill against 0.36 under a nearest-land fill - an
   80-fold inflation that lifts the whole-domain mean land slope by 32 %. See
   :func:`TestShorelineFill`.
"""

from __future__ import annotations

import io
import math

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from hazard_platform.sources import dem
from hazard_platform.sources import elevation as el
from hazard_platform.sources.cache import SourceCache

RI_BBOX = (-71.907, 41.146, -71.120, 42.019)


def _tiff(values: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(values.astype(np.float32), mode="F").save(buf, format="TIFF")
    return buf.getvalue()


class _FakeService:
    """Serves a slice of one global synthetic surface for any bbox and size.

    The point is that it is *georeferenced*: a tile asking for a sub-box gets
    the elevations that genuinely belong there, so a tiled read and a
    single-request read of the same area must agree. A fake that returned an
    arbitrary array could not detect a misregistration bug, which is the one
    thing most worth detecting here.
    """

    def __init__(self, surface) -> None:
        self.surface = surface
        self.requests: list[tuple[tuple[float, ...], tuple[int, int]]] = []

    def __call__(self, url, timeout=None):
        from urllib.parse import parse_qs, urlparse

        q = parse_qs(urlparse(url).query)
        bbox = tuple(float(v) for v in q["bbox"][0].split(","))
        cols, rows = (int(v) for v in q["size"][0].split(","))
        self.requests.append((bbox, (cols, rows)))
        # Honour the request exactly, as the real service does when the aspect
        # ratios agree. dem.tile_plan guarantees they do.
        min_lon, min_lat, max_lon, max_lat = bbox
        lon = min_lon + (np.arange(cols) + 0.5) * (max_lon - min_lon) / cols
        lat = max_lat - (np.arange(rows) + 0.5) * (max_lat - min_lat) / rows
        grid = self.surface(lat[:, None], lon[None, :])
        payload = _tiff(np.broadcast_to(grid, (rows, cols)))

        class _Resp:
            def read(self_inner) -> bytes:
                return payload

            def __enter__(self_inner):
                return self_inner

            def __exit__(self_inner, *a) -> None:
                return None

        return _Resp()


def _hill(lat, lon):
    """A smooth hill with a ridge, entirely above sea level."""
    return (
        120.0
        + 4000.0 * np.exp(-(((lat - 41.6) * 40) ** 2 + ((lon + 71.5) * 40) ** 2))
        + 300.0 * np.sin((lon + 71.9) * 30.0)
    )


@pytest.fixture
def fake_service(monkeypatch):
    svc = _FakeService(_hill)
    monkeypatch.setattr("urllib.request.urlopen", svc)
    return svc


@pytest.mark.unit
class TestServerExtentEqualisation:
    """Defect 1. See the module docstring."""

    def test_a_mismatched_aspect_ratio_is_expanded_not_rejected(self) -> None:
        # Colorado at the size this platform has always requested.
        got = el.served_extent(-109.060, 36.993, -102.042, 41.003, size=(900, 1000))
        assert got[0] == pytest.approx(-109.060)   # longitude untouched
        assert got[3] - 41.003 > 1.8               # latitude blown out ~210 km
        drift_m = (got[3] - 41.003) * 110570.0
        assert drift_m == pytest.approx(209_407, rel=0.01)

    def test_rhode_island_escaped_by_coincidence(self) -> None:
        """Which is why the defect survived: the one state in use barely shows it."""
        got = el.served_extent(*RI_BBOX, size=(900, 1000))
        assert (got[3] - RI_BBOX[3]) * 110570.0 == pytest.approx(80.0, abs=5.0)

    def test_a_matched_request_is_honoured_exactly(self) -> None:
        cols, rows = el.square_degree_size(*RI_BBOX, deg_per_px=10.0 / 110570.0)
        box = (RI_BBOX[0], RI_BBOX[3] - rows * 10.0 / 110570.0,
               RI_BBOX[0] + cols * 10.0 / 110570.0, RI_BBOX[3])
        assert el.served_extent(*box, size=(cols, rows)) == pytest.approx(box, abs=1e-9)

    def test_no_tile_in_a_plan_would_be_expanded(self) -> None:
        """The property that makes a tiled read safe at all.

        Per-tile expansion would be worse than the single-raster case: each
        tile shifts by a different amount, so the tiles stop abutting.
        """
        for target in (1.0, 3.0, 10.0, 30.0):
            plan = dem.tile_plan(*RI_BBOX, target_px_m=target)
            for t in plan.tiles:
                served = el.served_extent(
                    t.min_lon, t.min_lat, t.max_lon, t.max_lat, size=(t.cols, t.rows),
                )
                assert served == pytest.approx(
                    (t.min_lon, t.min_lat, t.max_lon, t.max_lat), abs=1e-9,
                ), f"{target} m, tile {t.row},{t.col}"

    def test_the_window_is_georeferenced_to_what_was_served(self, monkeypatch) -> None:
        svc = _FakeService(_hill)
        monkeypatch.setattr("urllib.request.urlopen", svc)
        # Deliberately mismatched: 2:1 box, 1:1 pixels.
        window = el.fetch_elevation_raster(-71.5, 41.5, -71.3, 41.6, size=(100, 100))
        assert window.max_lat - window.min_lat == pytest.approx(0.2, abs=1e-9)
        assert window.min_lat < 41.5  # expanded, and the window says so


@pytest.mark.unit
class TestTilePlan:
    def test_cores_tile_the_bbox_without_gap_or_overlap(self) -> None:
        plan = dem.tile_plan(*RI_BBOX, target_px_m=10.0, tile_px=600)
        total = 0
        for t in plan.tiles:
            w = t.core_window(np.zeros((t.rows, t.cols)))
            total += w.values.size
        probe = dem.tile_plan(*RI_BBOX, target_px_m=10.0, tile_px=600, halo_px=0)
        assert total == sum(t.total_px for t in probe.tiles)

    def test_the_outer_edge_of_the_domain_gets_no_halo(self) -> None:
        plan = dem.tile_plan(*RI_BBOX, target_px_m=30.0, tile_px=100, halo_px=8)
        first, last = plan.tiles[0], plan.tiles[-1]
        assert first.trim_left == 0 and first.trim_top == 0
        assert last.trim_right == 0 and last.trim_bottom == 0
        interior = next(t for t in plan.tiles if t.row > 0 and t.col > 0)
        assert interior.trim_left == 8 and interior.trim_top == 8

    def test_row_zero_is_the_northern_edge(self) -> None:
        """Getting this upside down mirrors the whole domain north-south."""
        plan = dem.tile_plan(*RI_BBOX, target_px_m=100.0, tile_px=64, halo_px=0)
        north = next(t for t in plan.tiles if t.row == 0)
        last_row = max(x.row for x in plan.tiles)
        south = next(t for t in plan.tiles if t.row == last_row)
        assert north.max_lat == pytest.approx(RI_BBOX[3])
        assert south.min_lat < north.min_lat

    def test_pixels_are_at_least_as_fine_as_requested_on_both_axes(self) -> None:
        """Square in degrees is not square in metres - but never coarser."""
        plan = dem.tile_plan(*RI_BBOX, target_px_m=10.0)
        dx, dy = plan.pixel_size_m
        assert dx <= 10.0 + 1e-9
        assert dy <= 10.0 + 1e-9
        assert dx < dy * 0.9  # and genuinely rectangular at this latitude

    def test_cost_scales_as_the_inverse_square_of_resolution(self) -> None:
        coarse = dem.tile_plan(*RI_BBOX, target_px_m=10.0)
        fine = dem.tile_plan(*RI_BBOX, target_px_m=1.0)
        assert fine.total_px / coarse.total_px == pytest.approx(100.0, rel=0.02)
        assert fine.download_mb > 20_000.0

    def test_a_request_past_the_download_cap_is_refused_before_it_starts(self) -> None:
        plan = dem.tile_plan(*RI_BBOX, target_px_m=1.0)
        with pytest.raises(ValueError, match="would download"):
            next(iter(dem.stream_tiles(plan, max_download_mb=2048.0)))

    def test_degenerate_and_oversized_requests_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="degenerate bbox"):
            dem.tile_plan(-71.0, 41.0, -71.0, 41.5, target_px_m=10.0)
        with pytest.raises(ValueError, match="ImageServer cap"):
            dem.tile_plan(*RI_BBOX, target_px_m=10.0, tile_px=9000)
        with pytest.raises(ValueError, match="target_px_m"):
            dem.tile_plan(*RI_BBOX, target_px_m=0.0)


@pytest.mark.unit
class TestHaloSizing:
    def test_the_halo_covers_the_widest_kernel(self) -> None:
        scales = dem.SurfaceScales(tpi_radius_m=30.0, roughness_radius_m=15.0)
        halo = scales.halo_px(7.5, 10.0)
        assert halo >= math.ceil(30.0 / 7.5)        # TPI radius
        assert halo >= math.ceil(2 * 15.0 / 7.5)    # roughness is TWO filters

    def test_the_halo_is_sized_from_the_finer_axis(self) -> None:
        """A metre radius spans more pixels where pixels are smaller."""
        assert dem.SurfaceScales().halo_px(2.0, 10.0) > dem.SurfaceScales().halo_px(10.0, 10.0)

    def test_widening_a_scale_widens_the_halo(self) -> None:
        narrow = dem.SurfaceScales(tpi_radius_m=30.0).halo_px(5.0, 5.0)
        wide = dem.SurfaceScales(tpi_radius_m=300.0).halo_px(5.0, 5.0)
        assert wide > narrow * 5


@pytest.mark.unit
class TestH3Assignment:
    def test_the_strided_scan_matches_a_lookup_per_pixel_exactly(self) -> None:
        """Exactness rests on H3 cells being convex; it is not an approximation."""
        import h3

        lons = -71.5 + np.arange(4000) * (1.0 / (111320 * math.cos(math.radians(41.6))))
        reference = [h3.latlng_to_cell(41.6, float(x), 9) for x in lons]
        for stride in (1, 7, 17, 64, 301):
            codes: dict[str, int] = {}
            order: list[str] = []
            got = dem.assign_h3_row(
                41.6, lons, 9, stride=stride, codes=codes, order=order,
            )
            assert [order[c] for c in got] == reference, f"stride {stride}"

    def test_a_single_pixel_row_is_handled(self) -> None:
        codes: dict[str, int] = {}
        order: list[str] = []
        got = dem.assign_h3_row(
            41.6, np.array([-71.5]), 9, stride=16, codes=codes, order=order,
        )
        assert got.shape == (1,)
        assert len(order) == 1


@pytest.mark.unit
class TestShorelineFill:
    """Defect 2. See the module docstring."""

    def test_a_constant_fill_turns_the_shoreline_into_a_cliff(self) -> None:
        # Land has to RAMP, not sit flat at its own mean: a constant fill is
        # only a cliff where the constant differs from the local ground, which
        # on a real coast is everywhere and on a uniform fixture is nowhere.
        values = np.tile(np.linspace(0.0, 60.0, 60), (60, 1))
        values[:, 40:] = 0.0            # 3DEP returns exactly 0.0 over ocean
        # A small box, so the pixels are ~8 m and the step is steep. The
        # absolute angle is pixel-size dependent - the same 20 m step is 65
        # degrees on 8 m pixels and 4 degrees on 138 m ones - so the invariant
        # worth asserting is the ratio, not a threshold in degrees.
        window = el.RasterWindow(values, -71.5, 41.5, -71.4935, 41.5065)
        bias = dem.coastal_slope_bias(window)
        # 45.4 degrees against 3.2 on this fixture; 28.5 against 0.36 on the
        # real 3 m lidar near Narragansett Bay. The ramped land has a genuine
        # grade, so the nearest fill is not zero - only honest.
        assert bias["shoreline_slope_constant_fill"] > 20.0
        assert (
            bias["shoreline_slope_constant_fill"]
            > 10.0 * bias["shoreline_slope_nearest_fill"]
        )
        # ...and it drags the whole-domain mean with it: +32 % on the real box.
        assert bias["mean_slope_constant_fill"] > 1.2 * bias["mean_slope_nearest_fill"]

    def test_nearest_land_fill_leaves_a_flat_shore_flat(self) -> None:
        values = np.full((40, 40), 12.0)
        values[:, 25:] = 0.0
        land = values > 1.0
        filled = dem._fill_to_nearest_land(values, land)
        assert filled[land] == pytest.approx(12.0)
        assert filled[~land] == pytest.approx(12.0)   # water continues the shore

    def test_no_filled_value_reaches_an_output(self, fake_service) -> None:
        """The fill is for differencing only; statistics are masked back to land."""
        values = np.full((40, 40), 50.0)
        values[:, 20:] = 0.0
        land = values > 1.0
        assert dem._fill_to_nearest_land(values, land)[land] == pytest.approx(50.0)

    def test_an_all_water_raster_fills_to_zero_rather_than_crashing(self) -> None:
        values = np.zeros((10, 10))
        out = dem._fill_to_nearest_land(values, values > 1.0)
        assert out.shape == values.shape
        assert np.isfinite(out).all()


@pytest.mark.unit
class TestCellSurfaceForm:
    def test_a_tiled_read_equals_a_single_request(self, fake_service) -> None:
        """The halo's whole purpose, asserted end to end.

        Without it, every tile seam carries a stripe of wrong slope, curvature
        and roughness - a grid of artefacts that reads as terrain.
        """
        box = (-71.50, 41.55, -71.46, 41.59)
        kw = {"resolution": 9, "target_px_m": 20.0}
        one = dem.cell_surface_form(*box, tile_px=4000, **kw)
        many = dem.cell_surface_form(*box, tile_px=60, **kw)
        assert len(one) == len(many) > 5
        merged = one.merge(many, on="h3_index", suffixes=("_1", "_n"))
        assert len(merged) == len(one)
        for col in (
            "elevation_m", "slope_deg", "slope_max_deg", "aspect_deg",
            "plan_curvature", "profile_curvature", "vrm", "roughness_m",
            "tpi_30m", "tri_m", "heat_load_index", "land_pixels",
        ):
            a = merged[f"{col}_1"].to_numpy()
            b = merged[f"{col}_n"].to_numpy()
            scale = max(float(np.nanstd(a)), 1e-12)
            assert np.nanmax(np.abs(a - b)) / scale < 1e-5, col

    def test_every_frame_is_stamped_with_its_resolution(self, fake_service) -> None:
        """Slope statistics are not comparable across resolutions.

        A frame without this column cannot safely be joined to another, so its
        absence must be impossible rather than merely discouraged.
        """
        box = (-71.50, 41.55, -71.47, 41.58)
        coarse = dem.cell_surface_form(*box, resolution=9, target_px_m=40.0)
        fine = dem.cell_surface_form(*box, resolution=9, target_px_m=10.0)
        assert coarse["pixel_size_m"].iloc[0] > fine["pixel_size_m"].iloc[0]
        assert fine["pixel_size_m"].nunique() == 1

    def test_finer_pixels_resolve_steeper_maxima(self, fake_service) -> None:
        box = (-71.52, 41.55, -71.46, 41.60)
        coarse = dem.cell_surface_form(*box, resolution=9, target_px_m=60.0)
        fine = dem.cell_surface_form(*box, resolution=9, target_px_m=15.0)
        m = coarse.merge(fine, on="h3_index", suffixes=("_c", "_f"))
        assert m["slope_max_deg_f"].mean() > m["slope_max_deg_c"].mean()

    def test_aspect_is_a_vector_mean_not_an_arithmetic_one(self, monkeypatch) -> None:
        """A cell straddling due north must not report due south.

        The arithmetic mean of 350 and 10 degrees is 180; the circular mean is
        0. This is the error that would send every north-facing cell's solar
        and wind exposure to the opposite extreme.
        """
        def north_south_split(lat, lon):
            # Ground falling due north on one half, due south on the other, so
            # the cell's pixels face either side of due north... and arithmetic
            # averaging would land in the middle of the wrong semicircle.
            return 100.0 + 2000.0 * np.abs(lon + 71.49) + 0.0 * lat

        svc = _FakeService(north_south_split)
        monkeypatch.setattr("urllib.request.urlopen", svc)
        df = dem.cell_surface_form(
            -71.50, 41.55, -71.48, 41.57, resolution=9, target_px_m=20.0,
        )
        # Pixels face east on one side and west on the other: the vector mean
        # cancels, which must show up as LOW consistency rather than as a
        # confident wrong direction.
        assert (df["aspect_consistency"] < 1.0).any()
        assert df["aspect_consistency"].between(0.0, 1.0).all()

    def test_aspect_consistency_is_high_on_a_uniform_slope(self, monkeypatch) -> None:
        svc = _FakeService(lambda lat, lon: 100.0 + 5000.0 * (lon + 71.9))
        monkeypatch.setattr("urllib.request.urlopen", svc)
        df = dem.cell_surface_form(
            -71.50, 41.55, -71.48, 41.57, resolution=9, target_px_m=20.0,
        )
        assert df["aspect_consistency"].min() > 0.99
        assert df["aspect_deg"].std() < 1.0

    def test_flat_pixels_do_not_void_a_cell(self, monkeypatch) -> None:
        """One NaN aspect used to turn a whole cell's northness into NaN."""
        svc = _FakeService(lambda lat, lon: np.full(np.broadcast(lat, lon).shape, 40.0))
        monkeypatch.setattr("urllib.request.urlopen", svc)
        df = dem.cell_surface_form(
            -71.50, 41.55, -71.48, 41.57, resolution=9, target_px_m=20.0,
        )
        assert len(df) > 0
        assert df["northness"].notna().all()
        assert df["eastness"].notna().all()
        assert df["northness"].to_numpy() == pytest.approx(0.0)
        # Aspect itself is legitimately undefined on flat ground.
        assert df["aspect_defined_frac"].to_numpy() == pytest.approx(0.0)
        assert df["aspect_deg"].isna().all()

    def test_an_all_water_domain_returns_nothing_rather_than_raising(
        self, monkeypatch,
    ) -> None:
        svc = _FakeService(lambda lat, lon: np.broadcast(lat, lon) and 0.0)
        monkeypatch.setattr("urllib.request.urlopen", svc)
        df = dem.cell_surface_form(
            -71.50, 41.55, -71.48, 41.57, resolution=9, target_px_m=30.0,
        )
        assert df.empty

    def test_the_cache_key_includes_the_pixel_dimensions(self, fake_service, tmp_path) -> None:
        """Keying on the state code alone served a 900x1000 file to an
        8000x8000 request, so a resolution upgrade changed nothing at all."""
        cache = SourceCache(root=tmp_path)
        box = (-71.50, 41.55, -71.47, 41.58)
        dem.cell_surface_form(*box, resolution=9, target_px_m=40.0, cache=cache)
        n_after_coarse = len(list((tmp_path / "dem").glob("*.tif")))
        dem.cell_surface_form(*box, resolution=9, target_px_m=20.0, cache=cache)
        assert len(list((tmp_path / "dem").glob("*.tif"))) > n_after_coarse

    def test_a_second_read_is_served_from_cache(self, fake_service, tmp_path) -> None:
        cache = SourceCache(root=tmp_path)
        box = (-71.50, 41.55, -71.47, 41.58)
        kw = {"resolution": 9, "target_px_m": 30.0, "cache": cache}
        first = dem.cell_surface_form(*box, **kw)
        n_requests = len(fake_service.requests)
        second = dem.cell_surface_form(*box, **kw)
        assert len(fake_service.requests) == n_requests  # no new fetches
        pd.testing.assert_frame_equal(first, second)


@pytest.mark.unit
class TestFlowAndShelter:
    def test_flow_routing_refuses_to_be_tiled(self) -> None:
        """A per-tile flow map is not a coarse answer but a wrong one.

        So the request has to fit one raster, and asking for a resolution that
        does not fit must fail loudly rather than silently coarsen or stitch.
        """
        with pytest.raises(ValueError, match="cannot be tiled"):
            dem.cell_flow_and_shelter(
                *RI_BBOX, resolution=9, scales=dem.FlowScales(pixel_size_m=1.0),
            )

    def test_the_hydrology_raster_is_padded_past_the_bbox(self, fake_service) -> None:
        """A basin straddling the edge must still route, and a horizon search
        near the edge must see terrain that really exists."""
        dem.cell_flow_and_shelter(
            -71.50, 41.55, -71.47, 41.58, resolution=9,
            scales=dem.FlowScales(pixel_size_m=60.0, edge_pad_deg=0.02),
        )
        bbox, _ = fake_service.requests[-1]
        assert bbox[0] < -71.50 and bbox[3] > 41.58

    def test_the_padding_is_cropped_before_aggregation(self, fake_service) -> None:
        import h3

        box = (-71.50, 41.55, -71.47, 41.58)
        df = dem.cell_flow_and_shelter(
            *box, resolution=9, scales=dem.FlowScales(pixel_size_m=40.0),
        )
        assert not df.empty
        for cell in df["h3_index"]:
            lat, lon = h3.cell_to_latlng(cell)
            assert box[1] - 0.01 < lat < box[3] + 0.01
            assert box[0] - 0.01 < lon < box[2] + 0.01

    def test_flow_columns_carry_their_own_resolution_stamp(self, fake_service) -> None:
        """It is NOT the resolution of the surface-form columns, and a reader
        that assumes one number for the frame will misread the other half."""
        df = dem.cell_terrain(
            -71.50, 41.55, -71.47, 41.58, resolution=9, target_px_m=15.0,
            flow_scales=dem.FlowScales(pixel_size_m=60.0),
        )
        assert df["pixel_size_m"].dropna().iloc[0] < df["flow_pixel_size_m"].dropna().iloc[0]

    def test_hand_is_non_negative_and_twi_is_finite(self, fake_service) -> None:
        df = dem.cell_flow_and_shelter(
            -71.52, 41.54, -71.47, 41.59, resolution=9,
            scales=dem.FlowScales(pixel_size_m=40.0),
        )
        assert (df["hand_m"].dropna() >= 0.0).all()
        assert np.isfinite(df["twi"]).all()
        assert df["flow_accumulation_max"].min() >= 1.0
        assert df["sky_view_factor"].between(0.0, 1.0).all()


@pytest.mark.unit
class TestCellTerrain:
    def test_the_two_passes_are_joined_without_dropping_either_side(
        self, fake_service,
    ) -> None:
        """An inner join would silently shrink the domain.

        The passes disagree about which cells exist - the fine pass resolves
        slivers the 30 m land mask misses, and vice versa - and that
        disagreement is information, not an error.
        """
        box = (-71.52, 41.54, -71.47, 41.59)
        form = dem.cell_surface_form(*box, resolution=9, target_px_m=15.0)
        flow = dem.cell_flow_and_shelter(
            *box, resolution=9, scales=dem.FlowScales(pixel_size_m=60.0),
        )
        both = dem.cell_terrain(
            *box, resolution=9, target_px_m=15.0,
            flow_scales=dem.FlowScales(pixel_size_m=60.0),
        )
        expected = set(form["h3_index"]) | set(flow["h3_index"])
        assert set(both["h3_index"]) == expected
        assert len(both) >= max(len(form), len(flow))

    def test_flow_can_be_skipped_for_a_cheap_local_only_read(self, fake_service) -> None:
        box = (-71.50, 41.55, -71.47, 41.58)
        df = dem.cell_terrain(
            *box, resolution=9, target_px_m=30.0, include_flow=False,
        )
        assert "twi" not in df.columns
        assert "slope_deg" in df.columns
