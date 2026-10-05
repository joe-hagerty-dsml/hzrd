"""Tests for the surveyed-hydrography reader.

Two silent failures are pinned here, both measured against the live services
and both of which return a plausible empty answer rather than an error.

**NWI's fields are table-prefixed.** ``Wetlands.WETLAND_TYPE``, not
``WETLAND_TYPE``, because the layer is a join. Asking for the unprefixed name
returns **zero features with HTTP 200** - no error, no warning, an empty answer
that reads as "there are no wetlands in Rhode Island". There are 50 844.

**NHD types the same field differently per generalisation.** ``FType`` is
``esriFieldTypeString`` in the small-scale layers (4, 10, 7) and
``esriFieldTypeInteger`` in the large-scale ones (6, 12, 9). So
``FType IN (460, 558)`` is correct for one pair and silently empty for the
other.
"""

from __future__ import annotations

import json
import urllib.parse

import pytest

from hazard_platform.sources import nhd

RI_BBOX = (-71.907, 41.146, -71.120, 42.019)


def _where_of(url: str) -> str:
    """The ``where`` clause from a query URL, parsed rather than grepped.

    Asserting against the whole URL does not work and the reason is worth
    recording: the bbox string ``41.146000`` contains ``460``, so
    ``assert "460" not in url`` fails on a URL whose where-clause correctly
    uses ``'StreamRiver'``. Parse the parameter and test that.
    """
    query = urllib.parse.urlparse(url).query
    return urllib.parse.parse_qs(query).get("where", [""])[0]


class _Response:
    def __init__(self, payload: object) -> None:
        self._payload = json.dumps(payload).encode()

    def read(self) -> bytes:
        return self._payload

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


@pytest.mark.unit
class TestTheFtypeTypeIsAsked_NotAssumed:
    def test_a_string_layer_gets_quoted_names(self, monkeypatch) -> None:
        seen: list[str] = []

        def fake(url: str, timeout: float = 0) -> _Response:
            seen.append(url)
            if "?f=json" in url and "/query" not in url:
                return _Response(
                    {"fields": [{"name": "FType", "type": "esriFieldTypeString"}]},
                )
            if "returnCountOnly=true" in url:
                return _Response({"count": 3})
            return _Response({"type": "FeatureCollection", "features": []})

        monkeypatch.setattr(nhd.urllib.request, "urlopen", fake)
        rivers = next(f for f in nhd.FEATURE_SETS if f.key == "rivers")
        with pytest.raises(RuntimeError, match="returned none"):
            nhd.fetch_layer(rivers, RI_BBOX)
        where = _where_of(
            next(u for u in seen if "/query" in u and "geojson" in u),
        )
        assert "'StreamRiver'" in where
        assert "460" not in where

    def test_an_integer_layer_gets_bare_codes(self, monkeypatch) -> None:
        seen: list[str] = []

        def fake(url: str, timeout: float = 0) -> _Response:
            seen.append(url)
            if "?f=json" in url and "/query" not in url:
                return _Response(
                    {"fields": [{"name": "FType", "type": "esriFieldTypeInteger"}]},
                )
            if "returnCountOnly=true" in url:
                return _Response({"count": 0})
            return _Response({"type": "FeatureCollection", "features": []})

        monkeypatch.setattr(nhd.urllib.request, "urlopen", fake)
        rivers = next(f for f in nhd.FEATURE_SETS if f.key == "rivers")
        nhd.fetch_layer(rivers, RI_BBOX)
        where = _where_of(
            next(u for u in seen if "/query" in u and "geojson" in u),
        )
        assert "460" in where
        assert "StreamRiver" not in where

    def test_unreadable_metadata_assumes_the_default_layers_convention(
        self, monkeypatch,
    ) -> None:
        """Small-scale layers are what this module requests by default, and
        those are the string ones."""
        def fake(url: str, timeout: float = 0) -> _Response:
            if "?f=json" in url and "/query" not in url:
                raise OSError("metadata unreachable")
            return _Response({"type": "FeatureCollection", "features": []})

        monkeypatch.setattr(nhd.urllib.request, "urlopen", fake)
        rivers = next(f for f in nhd.FEATURE_SETS if f.key == "rivers")
        assert nhd._ftype_is_string(rivers, timeout_s=1.0) is True

    def test_every_ftype_constant_carries_both_a_name_and_a_code(self) -> None:
        for feature_set in nhd.FEATURE_SETS:
            for entry in feature_set.ftypes:
                assert isinstance(entry, tuple), feature_set.key
                name, code = entry
                assert isinstance(name, str) and name
                assert isinstance(code, int)


@pytest.mark.unit
class TestTheSilentZeroIsCaught:
    def test_a_layer_with_features_returning_none_raises(self, monkeypatch) -> None:
        """The NWI case: HTTP 200, an empty FeatureCollection, and 50 844
        features actually present."""
        def fake(url: str, timeout: float = 0) -> _Response:
            if "?f=json" in url and "/query" not in url:
                return _Response({"fields": []})
            if "returnCountOnly=true" in url:
                return _Response({"count": 50_844})
            return _Response({"type": "FeatureCollection", "features": []})

        monkeypatch.setattr(nhd.urllib.request, "urlopen", fake)
        wetlands = next(f for f in nhd.FEATURE_SETS if f.key == "nwi_wetlands")
        with pytest.raises(RuntimeError, match="table-prefixed"):
            nhd.fetch_layer(wetlands, RI_BBOX)

    def test_a_genuinely_empty_bbox_is_not_an_error(self, monkeypatch) -> None:
        """"No lakes here" has to stay distinguishable from "the query was
        wrong"."""
        def fake(url: str, timeout: float = 0) -> _Response:
            if "?f=json" in url and "/query" not in url:
                return _Response({"fields": []})
            if "returnCountOnly=true" in url:
                return _Response({"count": 0})
            return _Response({"type": "FeatureCollection", "features": []})

        monkeypatch.setattr(nhd.urllib.request, "urlopen", fake)
        lakes = next(f for f in nhd.FEATURE_SETS if f.key == "lakes")
        got = nhd.fetch_layer(lakes, RI_BBOX)
        assert got["features"] == []

    def test_an_unavailable_count_skips_the_check_rather_than_failing(
        self, monkeypatch,
    ) -> None:
        def fake(url: str, timeout: float = 0) -> _Response:
            if "returnCountOnly=true" in url:
                raise OSError("count endpoint down")
            if "?f=json" in url and "/query" not in url:
                return _Response({"fields": []})
            return _Response({"type": "FeatureCollection", "features": []})

        monkeypatch.setattr(nhd.urllib.request, "urlopen", fake)
        lakes = next(f for f in nhd.FEATURE_SETS if f.key == "lakes")
        assert nhd.fetch_layer(lakes, RI_BBOX)["features"] == []


@pytest.mark.unit
class TestPagingAndCaps:
    def test_paging_continues_until_a_short_page(self, monkeypatch) -> None:
        """NHD caps a query at 2000 records, so 2662 rivers need two pages -
        and stopping after one silently drops a quarter of the state."""
        calls = {"n": 0}

        def fake(url: str, timeout: float = 0) -> _Response:
            if "?f=json" in url and "/query" not in url:
                return _Response({"fields": []})
            if "returnCountOnly=true" in url:
                return _Response({"count": 2662})
            calls["n"] += 1
            page = 2000 if calls["n"] == 1 else 662
            return _Response({
                "type": "FeatureCollection",
                "features": [{"geometry": None, "properties": {}}] * page,
            })

        monkeypatch.setattr(nhd.urllib.request, "urlopen", fake)
        rivers = next(f for f in nhd.FEATURE_SETS if f.key == "rivers")
        got = nhd.fetch_layer(rivers, RI_BBOX)
        assert len(got["features"]) == 2662
        assert calls["n"] == 2

    def test_the_cap_warns_rather_than_truncating_quietly(
        self, monkeypatch, caplog,
    ) -> None:
        def fake(url: str, timeout: float = 0) -> _Response:
            if "?f=json" in url and "/query" not in url:
                return _Response({"fields": []})
            if "returnCountOnly=true" in url:
                return _Response({"count": 99_999})
            return _Response({
                "type": "FeatureCollection",
                "features": [{"geometry": None, "properties": {}}] * 2000,
            })

        monkeypatch.setattr(nhd.urllib.request, "urlopen", fake)
        rivers = next(f for f in nhd.FEATURE_SETS if f.key == "rivers")
        with caplog.at_level("WARNING"):
            got = nhd.fetch_layer(rivers, RI_BBOX, max_features=4000)
        assert len(got["features"]) == 4000
        assert any("capped" in r.message for r in caplog.records)

    def test_a_service_error_payload_is_raised_not_parsed(self, monkeypatch) -> None:
        def fake(url: str, timeout: float = 0) -> _Response:
            if "?f=json" in url and "/query" not in url:
                return _Response({"fields": []})
            if "returnCountOnly=true" in url:
                return _Response({"count": 5})
            return _Response({"error": {"code": 400, "message": "bad where"}})

        monkeypatch.setattr(nhd.urllib.request, "urlopen", fake)
        lakes = next(f for f in nhd.FEATURE_SETS if f.key == "lakes")
        with pytest.raises(RuntimeError, match="service error"):
            nhd.fetch_layer(lakes, RI_BBOX)

    def test_the_cache_is_read_without_touching_the_network(self, tmp_path) -> None:
        payload = {"type": "FeatureCollection", "features": [], "properties": {}}
        path = tmp_path / "cached.geojson"
        path.write_text(json.dumps(payload))
        lakes = next(f for f in nhd.FEATURE_SETS if f.key == "lakes")
        assert nhd.fetch_layer(lakes, RI_BBOX, cache_path=path) == payload


@pytest.mark.unit
class TestFetchHydrography:
    def test_one_failing_theme_does_not_cost_the_others(self, monkeypatch) -> None:
        """A dashboard must still draw its lakes when the river service is
        down, and the absence has to be visible in the log rather than look
        like 'there are no rivers here'."""
        def fake(feature_set, bbox, **kwargs):
            if feature_set.key == "rivers":
                raise OSError("service down")
            return {"type": "FeatureCollection", "features": [1, 2]}

        monkeypatch.setattr(nhd, "fetch_layer", fake)
        got = nhd.fetch_hydrography(
            RI_BBOX, sets=("ocean", "lakes", "rivers"),
        )
        assert set(got) == {"ocean", "lakes"}

    def test_large_scale_swaps_the_layer_ids(self, monkeypatch) -> None:
        """21 805 flowlines over Rhode Island against 2 842 - appropriate for
        a corridor bbox and not for a state."""
        seen: list[int] = []

        def fake(feature_set, bbox, **kwargs):
            seen.append(feature_set.layer)
            return {"type": "FeatureCollection", "features": []}

        monkeypatch.setattr(nhd, "fetch_layer", fake)
        nhd.fetch_hydrography(RI_BBOX, sets=("rivers",), large_scale=True)
        assert seen == [nhd.LARGE_SCALE_LAYERS["rivers"]]

    def test_the_default_sets_are_the_small_scale_layers(self) -> None:
        for feature_set in nhd.FEATURE_SETS:
            if feature_set.key in nhd.LARGE_SCALE_LAYERS:
                assert feature_set.layer != nhd.LARGE_SCALE_LAYERS[feature_set.key]

    def test_every_theme_states_what_it_means_for_flooding(self) -> None:
        for feature_set in nhd.FEATURE_SETS:
            assert len(feature_set.note) > 20, feature_set.key
