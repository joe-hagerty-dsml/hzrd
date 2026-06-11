"""Tests for the structural-uncertainty ensemble harness."""

from __future__ import annotations

import pytest

from hazard_platform.sensitivity.parameters import ALL_MANIFESTS
from hazard_platform.sensitivity.structural import (
    StructuralConfig, run_structural_ensemble, summarize_ensemble, variants_for,
)


@pytest.mark.unit
def test_variants_catalogued_for_known_hazards() -> None:
    for hk in ("drought", "ice", "wind", "corrosion"):
        v = variants_for(hk)
        assert len(v) >= 2, f"{hk} should have at least 2 structural variants"


@pytest.mark.unit
def test_unknown_hazard_returns_empty_list() -> None:
    assert variants_for("not_a_hazard") == []


@pytest.mark.unit
def test_ensemble_run_produces_n_per_variant() -> None:
    variants = variants_for("drought")
    cfg = StructuralConfig(n_samples=10, seed=0)
    samples = run_structural_ensemble(ALL_MANIFESTS["drought"], variants, config=cfg)
    assert len(samples) == cfg.n_samples * len(variants)
    assert set(samples["variant"].unique()) == {v.name for v in variants}


@pytest.mark.unit
def test_summarize_returns_one_row_per_variant() -> None:
    variants = variants_for("ice")
    cfg = StructuralConfig(n_samples=12, seed=1)
    samples = run_structural_ensemble(ALL_MANIFESTS["ice"], variants, config=cfg)
    summary = summarize_ensemble(samples)
    assert len(summary) == len(variants)
    assert {"variant", "n", "mean", "std", "p05", "p50", "p95"} <= set(summary.columns)


@pytest.mark.unit
def test_variants_for_drought_describe_their_PET_choice() -> None:
    names = {v.name for v in variants_for("drought")}
    assert any("Hargreaves" in n for n in names)
    assert any("Priestley" in n or "PT" in n for n in names)
