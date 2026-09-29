"""Tests for the analytical (sympy) hazard formulations."""

from __future__ import annotations

import pytest
import sympy as sp

from hazard_platform.sensitivity.analytical import (
    ANALYTICAL_MODELS, AnalyticalModel, analytical_table,
)
from hazard_platform.sensitivity.parameters import ALL_MANIFESTS


@pytest.mark.unit
def test_every_analytical_model_covers_its_hazard() -> None:
    expected_hazards = {
        "wind", "drought", "ice", "snow", "soil", "thermal", "corrosion",
        "flood", "frost_heave", "wet_dry", "salt_spray",
        "wind_fatigue", "thermal_sag", "galloping",
    }
    assert set(ANALYTICAL_MODELS) == expected_hazards


@pytest.mark.unit
def test_each_symbol_appears_in_the_formula() -> None:
    for model in ANALYTICAL_MODELS.values():
        free = model.formula.free_symbols
        for sym in model.symbols.values():
            assert sym in free, f"{model.hazard_key}: {sym} not in formula"


@pytest.mark.unit
def test_partial_returns_a_sympy_expr() -> None:
    wind = ANALYTICAL_MODELS["wind"]
    d = wind.partial("wind_speed_mps")
    assert isinstance(d, sp.Expr)
    # Partial of (1/1000) v^2 G^2 f (1-z/2) wrt v is (1/500) v G^2 f (1-z/2).
    v, G, f, z = (wind.symbols["wind_speed_mps"], wind.symbols["gust_factor"],
                  wind.symbols["marine_exposure"], wind.symbols["z0_m"])
    expected = sp.Rational(1, 500) * v * G**2 * f * (1 - z / 2)
    assert sp.simplify(d - expected) == 0


@pytest.mark.unit
def test_evaluate_at_baseline_returns_float() -> None:
    wind = ANALYTICAL_MODELS["wind"]
    H = wind.evaluate({
        "wind_speed_mps": 7.0, "gust_factor": 1.7,
        "marine_exposure": 0.4, "z0_m": 0.5,
    })
    assert isinstance(H, float)
    assert H > 0


@pytest.mark.unit
def test_analytical_partial_matches_hand_derivative_for_wind() -> None:
    """For H = c·v²·G²·f·(1-z/2): ∂H/∂v = 2c·v·G²·f·(1-z/2)."""
    wind = ANALYTICAL_MODELS["wind"]
    vals = {"wind_speed_mps": 5.0, "gust_factor": 2.0, "marine_exposure": 0.5, "z0_m": 0.4}
    c = 1 / 1000.0
    expected = 2 * c * vals["wind_speed_mps"] * vals["gust_factor"]**2 * vals["marine_exposure"] * (1 - vals["z0_m"] / 2)
    actual = wind.evaluate_partial("wind_speed_mps", vals)
    assert actual == pytest.approx(expected, rel=1e-9)


@pytest.mark.unit
def test_partial_latex_contains_partial_symbol() -> None:
    wind = ANALYTICAL_MODELS["wind"]
    tex = wind.partial_latex("wind_speed_mps")
    assert "\\partial" in tex
    assert "v" in tex


@pytest.mark.unit
def test_analytical_table_returns_rows_for_known_baseline() -> None:
    baseline = {"wind_speed_mps": 7.0, "gust_factor": 1.7,
                "marine_exposure": 0.4, "z0_m": 0.5}
    rows = analytical_table("wind", baseline)
    assert len(rows) == 4
    by_name = {r["parameter"]: r for r in rows}
    # ∂H/∂v should be positive given the formulation.
    assert by_name["wind_speed_mps"]["analytical_dH_dx"] > 0


@pytest.mark.unit
def test_unknown_parameter_raises() -> None:
    with pytest.raises(KeyError):
        ANALYTICAL_MODELS["wind"].partial("nonexistent_param")


@pytest.mark.unit
def test_analytical_parameter_names_overlap_manifest() -> None:
    """Every analytical model's symbols should be a subset of the manifest's."""
    for hazard, model in ANALYTICAL_MODELS.items():
        manifest_names = {p.name for p in ALL_MANIFESTS[hazard].parameters}
        for sym_name in model.symbols:
            assert sym_name in manifest_names, (hazard, sym_name)
