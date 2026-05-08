"""Observation registry (skeleton).

TODO: ingest observation feeds (satellite, station, SCADA, OMS, field
inspection) into a single canonical registry frame.
"""

from __future__ import annotations


def register_observation_source(name: str, *, source_kind: str, latency_minutes: int):
    raise NotImplementedError("foundation/assimilation/observation_registry: TODO")
