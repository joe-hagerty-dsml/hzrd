"""Tests for the source-data cache."""

from __future__ import annotations

import pytest

from hazard_platform.sources.cache import SourceCache, default_cache_dir


@pytest.mark.unit
def test_cache_path_is_deterministic(tmp_path) -> None:
    cache = SourceCache(root=tmp_path)
    p1 = cache.path_for("gridmet", {"var": "tmmx", "year": 2020}, "nc")
    p2 = cache.path_for("gridmet", {"var": "tmmx", "year": 2020}, "nc")
    assert p1 == p2


@pytest.mark.unit
def test_cache_path_differs_by_key(tmp_path) -> None:
    cache = SourceCache(root=tmp_path)
    p1 = cache.path_for("gridmet", {"var": "tmmx", "year": 2020}, "nc")
    p2 = cache.path_for("gridmet", {"var": "tmmx", "year": 2021}, "nc")
    assert p1 != p2


@pytest.mark.unit
def test_has_only_after_write(tmp_path) -> None:
    cache = SourceCache(root=tmp_path)
    p = cache.path_for("gridmet", {"k": 1}, "nc")
    assert not cache.has(p)
    p.write_bytes(b"hi")
    assert cache.has(p)


@pytest.mark.unit
def test_env_default(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HZRD_CACHE_DIR", str(tmp_path / "custom"))
    assert default_cache_dir() == tmp_path / "custom"
