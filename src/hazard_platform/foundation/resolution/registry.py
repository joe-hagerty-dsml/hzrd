"""Per-source resolution registry (skeleton).

TODO: load source descriptors from configs/foundation/resolution.yaml
and validate native resolution / temporal cadence / CRS / resampling rule.
"""

from __future__ import annotations


def register_source(name: str, *, native_resolution_m: float, temporal_cadence: str, crs: str):
    raise NotImplementedError("foundation/resolution/registry.register_source: TODO")


def lookup_source(name: str):
    raise NotImplementedError("foundation/resolution/registry.lookup_source: TODO")
