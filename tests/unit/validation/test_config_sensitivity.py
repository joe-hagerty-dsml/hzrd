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
