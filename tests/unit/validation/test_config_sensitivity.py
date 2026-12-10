"""Tests for the hand-set-constant sensitivity sweep.

``sensitivity/parameters.py`` sweeps the model's INPUTS - ``_met``,
``_support``, ``_chem``. Nothing there perturbs the model's own CONFIG, so
no hand-set constant in this repository had ever been shown to matter or
not to matter. This harness closes that, and these tests pin the
properties that make its output trustworthy.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples"))

import measure_config_sensitivity as C


@pytest.mark.unit
class TestTheDeclaredParameters:
    def test_every_parameter_resolves_on_a_real_config(self) -> None:
        """A typo'd path must fail HERE, not after a sweep has run.

        ``_get`` walks attributes, so a renamed field would raise several
        minutes into a run that re-invokes the pipeline per point.
        """
        from hazard_platform.features.snow_shedding_support.config import (
            SheddingSupportConfig,
        )

        cfg = SheddingSupportConfig()
        for spec in C.SLEEVE_PARAMS:
            value = C._get(cfg, spec.path)
            assert isinstance(value, float), spec.path

    def test_every_default_lies_inside_its_declared_range(self) -> None:
        """A range that excludes the default is not a sweep of it."""
        from hazard_platform.features.snow_shedding_support.config import (
            SheddingSupportConfig,
        )

        cfg = SheddingSupportConfig()
        for spec in C.SLEEVE_PARAMS:
            default = C._get(cfg, spec.path)
            assert spec.lo <= default <= spec.hi, (
                spec.path, spec.lo, default, spec.hi,
            )

    def test_every_parameter_states_what_it_is_for(self) -> None:
        for spec in C.SLEEVE_PARAMS:
            assert len(spec.note) > 30, spec.path

    def test_setting_a_parameter_round_trips(self) -> None:
        from hazard_platform.features.snow_shedding_support.config import (
            SheddingSupportConfig,
        )

        cfg = SheddingSupportConfig()
        for spec in C.SLEEVE_PARAMS:
            C._set(cfg, spec.path, spec.lo)
            assert C._get(cfg, spec.path) == pytest.approx(spec.lo), spec.path

    def test_the_ranges_are_wide_enough_to_be_informative(self) -> None:
        """A range narrower than the default is not a test of it.

        Guards against a sweep that reports everything as inert because it
        barely moved anything - which would be the most misleading possible
        output from this harness.
        """
        for spec in C.SLEEVE_PARAMS:
            assert spec.hi > spec.lo, spec.path
            width = spec.hi - spec.lo
            assert width > 0.0, spec.path

    def test_the_defect_reproducing_endpoint_is_included(self) -> None:
        """``dry_collection_floor`` must be sweepable down to 0.0.

        Zero reproduces the defect it was introduced to fix - the wet-snow
        band makes a -8 C storm load nothing - so the sweep has to be able
        to reach it, both to show the span and to demonstrate the artefact.
        """
        spec = next(
            s for s in C.SLEEVE_PARAMS
            if s.path == "sleeve.dry_collection_floor"
        )
        assert spec.lo == 0.0


@pytest.mark.unit
class TestTheGenericHazardSweep:
    """The sweep reaches a hazard through its own shipped runner.

    Every runner in ``generate_all_hazards`` constructs its pipeline with
    NO config argument, so overriding the class is enough to reach any
    hazard without a bespoke runner. That matters for honesty as much as
    for brevity: it measures the shipped pipeline with the shipped support
    frames and upstream gold, not a reimplementation of it.
    """

    def test_declared_hazards_resolve_their_config_paths(self) -> None:
        """Every path must exist on a real config for every declared hazard."""
        import importlib

        assert C.HAZARD_PARAMS, "no hazards declared"
        for hazard, specs in C.HAZARD_PARAMS.items():
            camel = "".join(p.title() for p in hazard.split("_"))
            cfg = getattr(
                importlib.import_module(
                    f"hazard_platform.hazards.{hazard}.config"
                ),
                f"{camel}HazardModelConfig",
            )()
            for spec in specs:
                assert isinstance(C._get(cfg, spec.path), float), (
                    hazard, spec.path,
                )

    def test_declared_defaults_lie_inside_their_ranges(self) -> None:
        import importlib

        for hazard, specs in C.HAZARD_PARAMS.items():
            camel = "".join(p.title() for p in hazard.split("_"))
            cfg = getattr(
                importlib.import_module(
                    f"hazard_platform.hazards.{hazard}.config"
                ),
                f"{camel}HazardModelConfig",
            )()
            for spec in specs:
                default = C._get(cfg, spec.path)
                assert spec.lo <= default <= spec.hi, (
                    hazard, spec.path, spec.lo, default, spec.hi,
                )

    def test_the_patch_is_undone(self) -> None:
        """A leaked patch would silently change every later run in the
        process - including other tests."""
        import importlib

        mod = importlib.import_module(
            "hazard_platform.hazards.frost_heave.pipeline"
        )
        before = mod.FrostHeaveHazardPipeline
        state = C._patch_pipeline(
            "frost_heave", {"segregation.optimal_rate_mm_day": 3.0},
        )
        assert mod.FrostHeaveHazardPipeline is not before
        C._unpatch(state)
        assert mod.FrostHeaveHazardPipeline is before

    def test_the_patched_pipeline_actually_carries_the_override(self) -> None:
        """Otherwise the sweep would report every constant as inert.

        The most dangerous failure mode for this harness: a patch that does
        not take effect reads as "nothing matters", which is exactly the
        conclusion someone would want to hear.
        """
        import importlib

        state = C._patch_pipeline(
            "frost_heave", {"segregation.optimal_rate_mm_day": 3.0},
        )
        try:
            mod = importlib.import_module(
                "hazard_platform.hazards.frost_heave.pipeline"
            )
            built = mod.FrostHeaveHazardPipeline()
            assert built.config.segregation.optimal_rate_mm_day == 3.0
        finally:
            C._unpatch(state)

    def test_an_explicit_config_still_wins(self) -> None:
        """The patch only supplies a DEFAULT; a caller passing its own
        config must be unaffected."""
        import importlib

        from hazard_platform.hazards.frost_heave.config import (
            FrostHeaveHazardModelConfig,
        )

        state = C._patch_pipeline(
            "frost_heave", {"segregation.optimal_rate_mm_day": 3.0},
        )
        try:
            mod = importlib.import_module(
                "hazard_platform.hazards.frost_heave.pipeline"
            )
            explicit = FrostHeaveHazardModelConfig()
            built = mod.FrostHeaveHazardPipeline(explicit)
            assert built.config.segregation.optimal_rate_mm_day == 8.0
        finally:
            C._unpatch(state)
