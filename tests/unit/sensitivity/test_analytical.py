"""Tests for the analytical (sympy) hazard formulations."""

from __future__ import annotations

import pytest
import sympy as sp

from hazard_platform.sensitivity.analytical import (
    ANALYTICAL_MODELS,
    analytical_table,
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


@pytest.mark.unit
class TestMathMLRendering:
    """The formula cards used to be LaTeX typeset by MathJax from a CDN.
    Making the dashboards self-contained removed the CDN, and the cards then
    displayed their own source instead of rendering - the mathematics section
    stopped showing mathematics. These pin the replacement."""

    def test_every_model_emits_a_complete_math_element(self) -> None:
        from hazard_platform.sensitivity.analytical import ANALYTICAL_MODELS

        for key, model in ANALYTICAL_MODELS.items():
            out = model.formula_mathml()
            assert out.startswith("<math "), key
            assert out.endswith("</math>"), key
            assert 'display="block"' in out, key
            assert "http://www.w3.org/1998/Math/MathML" in out, key

    def test_every_partial_of_every_model_converts(self) -> None:
        """A formula that renders while one of its partials throws would
        leave a blank cell in the derivative table and no error anywhere."""
        from hazard_platform.sensitivity.analytical import ANALYTICAL_MODELS

        for key, model in ANALYTICAL_MODELS.items():
            for parameter in model.symbols:
                out = model.partial_mathml(parameter)
                assert out.startswith("<math "), f"{key}.{parameter}"

    def test_no_named_entities_survive(self) -> None:
        """sympy emits &InvisibleTimes; and friends. They happen to be in the
        HTML5 named character reference list, so a browser parsing the page
        as HTML resolves them - but not under XHTML or XML serialisation, and
        an unresolved entity renders as literal text in the middle of an
        equation."""
        import re

        from hazard_platform.sensitivity.analytical import ANALYTICAL_MODELS

        pattern = re.compile(r"&[A-Za-z][A-Za-z0-9]*;")
        for key, model in ANALYTICAL_MODELS.items():
            assert not pattern.search(model.formula_mathml()), key
            for parameter in model.symbols:
                assert not pattern.search(model.partial_mathml(parameter))

    def test_a_partial_uses_the_partial_sign_not_the_differential_d(
        self,
    ) -> None:
        """``sympy.Derivative`` renders U+2146, the differential d of an
        ORDINARY derivative. These formulations are multivariable, so the
        operator has to be U+2202."""
        from hazard_platform.sensitivity.analytical import ANALYTICAL_MODELS

        model = ANALYTICAL_MODELS["wind"]
        out = model.partial_mathml(next(iter(model.symbols)))
        assert "&#x2202;" in out or "∂" in out
        assert "\u2146" not in out  # the ordinary-derivative d

    def test_the_latex_methods_still_work(self) -> None:
        """Kept deliberately: the LaTeX is what a reader copies into a paper,
        and it is the title attribute the card falls back to."""
        from hazard_platform.sensitivity.analytical import ANALYTICAL_MODELS

        model = ANALYTICAL_MODELS["wind"]
        assert model.formula_latex().startswith("H ")
        assert "\\partial" in model.partial_latex(next(iter(model.symbols)))

    def test_mathml_is_far_smaller_than_a_typesetter(self) -> None:
        """The whole set has to stay small enough to inline on 16 pages."""
        from hazard_platform.sensitivity.analytical import ANALYTICAL_MODELS

        total = sum(
            len(m.formula_mathml()) for m in ANALYTICAL_MODELS.values()
        )
        assert total < 60_000, total

    def test_an_lhs_with_markup_characters_is_escaped(self) -> None:
        from hazard_platform.sensitivity.analytical import ANALYTICAL_MODELS

        out = ANALYTICAL_MODELS["wind"].formula_mathml(lhs="H<&>")
        assert "<mi>H&lt;&amp;&gt;</mi>" in out
