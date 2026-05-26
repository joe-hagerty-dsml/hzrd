"""Per-source resolution registry.

A small process-local registry mapping a source name to its
:class:`~hazard_platform.foundation.resolution.config.SourceDescriptor`
(native resolution, temporal cadence, CRS, resampling rule, conservation
rule). The :class:`ResolutionFrameworkPipeline` seeds an instance from the
config's ``sources`` list and emits it as ``foundation.resolution_registry``.

The registry is an explicit object rather than module-global state so two
pipelines can hold independent catalogs in the same process (the prior
skeleton implied global mutation, which made tests order-dependent).
"""

from __future__ import annotations

from hazard_platform.foundation.resolution.config import (
    CONSERVATION_RULES,
    SourceDescriptor,
    default_sources,
)


class ResolutionRegistry:
    """Name -> :class:`SourceDescriptor` lookup with validation on insert."""

    def __init__(self, sources: list[SourceDescriptor] | None = None) -> None:
        self._sources: dict[str, SourceDescriptor] = {}
        for desc in sources if sources is not None else default_sources():
            self.register(desc)

    def register(self, descriptor: SourceDescriptor) -> SourceDescriptor:
        """Add a source descriptor; rejects duplicates and bad conservation rules."""
        if descriptor.source_name in self._sources:
            raise ValueError(f"source {descriptor.source_name!r} already registered")
        if descriptor.native_resolution_m <= 0:
            raise ValueError(
                f"native_resolution_m must be positive; got {descriptor.native_resolution_m}"
            )
        if descriptor.conservation_rule not in CONSERVATION_RULES:
            raise ValueError(
                f"conservation_rule must be one of {CONSERVATION_RULES}; "
                f"got {descriptor.conservation_rule!r}"
            )
        self._sources[descriptor.source_name] = descriptor
        return descriptor

    def lookup(self, name: str) -> SourceDescriptor:
        """Return the descriptor for ``name`` or raise ``KeyError``."""
        if name not in self._sources:
            raise KeyError(f"source {name!r} is not registered")
        return self._sources[name]

    def names(self) -> list[str]:
        """Names of all registered sources."""
        return list(self._sources)

    def descriptors(self) -> list[SourceDescriptor]:
        """All registered source descriptors, in insertion order."""
        return list(self._sources.values())

    def __len__(self) -> int:
        """Number of registered sources."""
        return len(self._sources)


def register_source(
    registry: ResolutionRegistry,
    name: str,
    *,
    native_resolution_m: float,
    temporal_cadence: str = "daily",
    source_crs: str = "EPSG:4326",
    resampling_method: str = "bilinear",
    conservation_rule: str = "intensive",
) -> SourceDescriptor:
    """Convenience wrapper: build a :class:`SourceDescriptor` and register it."""
    return registry.register(
        SourceDescriptor(
            source_name=name,
            native_resolution_m=native_resolution_m,
            temporal_cadence=temporal_cadence,
            source_crs=source_crs,
            resampling_method=resampling_method,
            conservation_rule=conservation_rule,
        )
    )


def lookup_source(registry: ResolutionRegistry, name: str) -> SourceDescriptor:
    """Convenience wrapper around :meth:`ResolutionRegistry.lookup`."""
    return registry.lookup(name)
