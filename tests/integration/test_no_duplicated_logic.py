"""Phase D1: hold the line on duplicated logic across modules.

The foundation-first refactor exists so shared physics lives in one place and
hazards call it. Nothing enforced that, and the drift was substantial: when this
test was written, ``sigmoid`` was defined in all sixteen hazard kernel modules
and ``min_max_normalize`` in sixteen as well - 32 copies of two functions, and
not even consistent copies. ``sigmoid`` had **four** distinct bodies and
``min_max_normalize`` **five**, so hazards were quietly computing their indices
with different code.

Two of those variants genuinely differed numerically (the two-branch logistic is
not bitwise equal to the plain one), which is exactly why unchecked duplication
is dangerous: copies diverge, and nothing says so.

What counts as duplication
--------------------------
A function body of :data:`MIN_STATEMENTS` or more statements, docstring
stripped, that appears byte-identically in two or more modules. Below that
threshold a match is usually coincidence rather than copied logic - two
functions that both do ``return self.config`` are not a refactor opportunity.

Thin delegating wrappers are the SOLUTION, not the problem: a one-line
``return _numerics_kernels.logistic(z)`` in each hazard keeps the public kernel
name that manifests and tests reference while the logic lives once in
foundation. Those are single-statement bodies and so fall below the threshold by
construction.

:data:`ALLOWED` records what is knowingly still duplicated and why. Shrinking it
is the work; adding to it needs a reason that is about the code, not about the
inconvenience of fixing it.
"""

from __future__ import annotations

import ast
import hashlib
from collections import defaultdict
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[2] / "src" / "hazard_platform"

#: Bodies shorter than this are treated as incidental matches, not copies.
MIN_STATEMENTS = 3

#: Known, accepted duplication: function name -> why it is still repeated.
#: Every entry here is a straggler Phase D did not remove; the reason has to say
#: what makes consolidating it a different piece of work, not that it is fiddly.
ALLOWED: dict[str, str] = {
    # Layer-boundary boilerplate. Consolidating these means introducing shared
    # base classes in the features / viz layers, which is a structural change
    # rather than a lift of shared physics.
    "__init__": "constructor boilerplate; needs a shared base class, not a kernel",
    "summary": "per-support-package validation summary; same base-class question",
    "_generate_forecast": "forecast-interface boilerplate; base-class question",
    "reports_to_qa_frame": "QA frame assembly in two support packages",
    "run_forecast": "pipeline entry point duplicated between ice and snow",
    "_norm": "private normalization inside five feature builders",
    "_met": "per-pipeline met-column extraction helper",
    # Numeric helpers still to lift into foundation.numerics. These are the
    # same class of problem as sigmoid / min_max_normalize and are tracked as
    # the next consolidation pass, not as permanent exceptions.
    "_safe_normalize": "last-axis normalize with all-NaN -> zeros; lift pending",
    "normalize_load_min_max": "min-max plus a trailing clip; lift pending",
    "clip_outliers": "percentile clip; lift pending",
    "validate_temperature": "bounds clip preserving NaN; lift pending",
    "validate_range": "coerce out-of-range to NaN; lift pending",
    "validate_precipitation": "bounds clip preserving NaN; lift pending",
    "ensemble_exceedance_probability": (
        "shared by the two release-support hazards; lift pending"
    ),
    "_build_support_lookup": "pipeline plumbing duplicated between ice and snow",
}

#: Functions that must NEVER be duplicated again. These are the ones the
#: refactor actually consolidated, and the ones every hazard index depends on.
FORBIDDEN_DUPLICATES = ("sigmoid", "min_max_normalize")


def _strip_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return body[1:]
    return body



def _is_foundation_delegation(body: list[ast.stmt]) -> bool:
    """True if ``body`` is exactly ``return <foundation alias>.<fn>(...)``.

    The alias convention across this package is ``kernels as _<name>_kernels``,
    so a delegation is a Return of a Call whose func is an Attribute on a Name
    ending in ``_kernels``.
    """
    if len(body) != 1 or not isinstance(body[0], ast.Return):
        return False
    value = body[0].value
    if not isinstance(value, ast.Call) or not isinstance(value.func, ast.Attribute):
        return False
    owner = value.func.value
    return isinstance(owner, ast.Name) and owner.id.endswith("_kernels")

def _collect() -> dict[str, list[tuple[str, str, int]]]:
    """Map body-hash -> [(module, function, line)] across the package."""
    groups: dict[str, list[tuple[str, str, int]]] = defaultdict(list)
    for path in sorted(PACKAGE.rglob("*.py")):
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:  # pragma: no cover - a syntax error fails elsewhere
            continue
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            body = _strip_docstring(node.body)
            if len(body) < MIN_STATEMENTS:
                continue
            dumped = ast.dump(ast.Module(body=body, type_ignores=[]))
            digest = hashlib.sha1(dumped.encode()).hexdigest()
            rel = path.relative_to(PACKAGE).as_posix()
            groups[digest].append((rel, node.name, node.lineno))
    return groups


def _cross_module_duplicates() -> list[list[tuple[str, str, int]]]:
    out = []
    for members in _collect().values():
        if len({module for module, _, _ in members}) > 1:
            out.append(members)
    return out


@pytest.mark.integration
class TestNoDuplicatedLogic:
    def test_no_unaccounted_duplication(self) -> None:
        """Every cross-module duplicate is either removed or in ALLOWED."""
        offenders = []
        for members in _cross_module_duplicates():
            names = {name for _, name, _ in members}
            if names & set(ALLOWED):
                continue
            sites = "\n      ".join(
                f"{module}:{line} {name}" for module, name, line in members
            )
            offenders.append(f"  {sorted(names)} duplicated in:\n      {sites}")
        assert not offenders, (
            f"{len(offenders)} function body/bodies are duplicated across modules "
            "and not listed in ALLOWED. Lift the shared logic into a foundation "
            "kernel and leave a one-line delegating wrapper behind, or add an "
            "ALLOWED entry saying why that is the wrong move:\n"
            + "\n".join(offenders)
        )

    @pytest.mark.parametrize("name", FORBIDDEN_DUPLICATES)
    def test_the_consolidated_primitives_are_only_ever_delegations(self, name) -> None:
        """In ``hazards/``, these names must be one-line delegations, nothing else.

        Counting duplicate BODIES cannot police this: a re-inlined ``sigmoid`` is
        two statements, which is below MIN_STATEMENTS and therefore invisible to
        the scan above - and two statements is exactly what all sixteen original
        copies were. So the property checked here is structural instead of
        statistical: the body must be a single ``return`` of a call into a
        foundation module. Re-inlining the arithmetic fails, whatever its length.
        """
        offenders = []
        for path in sorted((PACKAGE / "hazards").rglob("*.py")):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if not isinstance(node, ast.FunctionDef) or node.name != name:
                    continue
                body = _strip_docstring(node.body)
                rel = path.relative_to(PACKAGE).as_posix()
                if not _is_foundation_delegation(body):
                    offenders.append(f"{rel}:{node.lineno}")
        assert not offenders, (
            f"{name} must delegate to a foundation kernel in every hazard, but "
            f"these re-implement it: {offenders}. Four divergent copies of "
            "sigmoid is what this prevents."
        )

    def test_the_allowlist_has_no_stale_entries(self) -> None:
        """An ALLOWED entry whose duplication is gone should be deleted.

        Otherwise the list grows into a permanent excuse and stops describing
        the codebase.
        """
        live = {
            name
            for members in _cross_module_duplicates()
            for _, name, _ in members
        }
        stale = sorted(set(ALLOWED) - live)
        assert not stale, (
            "these ALLOWED entries no longer match any duplication and should be "
            f"removed from the allowlist: {stale}"
        )

    def test_the_foundation_owns_the_primitives(self) -> None:
        """The consolidated bodies must live in foundation, not in a hazard."""
        from hazard_platform.foundation.numerics import kernels as numerics

        assert numerics.min_max_normalize is not None
        assert numerics.logistic is not None
        assert numerics.logistic_stable is not None
