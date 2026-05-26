"""Tests for the resolution source registry."""

from __future__ import annotations

import pytest

from hazard_platform.foundation.resolution.config import SourceDescriptor
from hazard_platform.foundation.resolution.registry import (
    ResolutionRegistry,
    lookup_source,
    register_source,
)


@pytest.mark.unit
def test_default_registry_seeded_from_config() -> None:
    reg = ResolutionRegistry()
    assert len(reg) >= 6
    assert "gridmet" in reg.names()
    desc = reg.lookup("gridmet")
    assert desc.native_resolution_m == 4000.0


@pytest.mark.unit
def test_register_and_lookup_roundtrip() -> None:
    reg = ResolutionRegistry(sources=[])
    register_source(reg, "custom", native_resolution_m=250.0, conservation_rule="extensive")
    desc = lookup_source(reg, "custom")
    assert desc.native_resolution_m == 250.0
    assert desc.conservation_rule == "extensive"


@pytest.mark.unit
def test_duplicate_registration_rejected() -> None:
    reg = ResolutionRegistry(sources=[])
    register_source(reg, "x", native_resolution_m=10.0)
    with pytest.raises(ValueError, match="already registered"):
        register_source(reg, "x", native_resolution_m=20.0)


@pytest.mark.unit
def test_unknown_lookup_raises() -> None:
    reg = ResolutionRegistry(sources=[])
    with pytest.raises(KeyError, match="not registered"):
        reg.lookup("nope")


@pytest.mark.unit
def test_bad_conservation_rule_rejected() -> None:
    reg = ResolutionRegistry(sources=[])
    with pytest.raises(ValueError, match="conservation_rule"):
        reg.register(
            SourceDescriptor(
                source_name="bad", native_resolution_m=10.0, conservation_rule="weird"
            )
        )


@pytest.mark.unit
def test_nonpositive_resolution_rejected() -> None:
    reg = ResolutionRegistry(sources=[])
    with pytest.raises(ValueError, match="native_resolution_m"):
        reg.register(SourceDescriptor(source_name="z", native_resolution_m=0.0))
