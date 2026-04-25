"""Base class for foundational engine pipelines.

Engine pipelines are pure pandas: they accept input DataFrames, call numpy
kernels, and return a dict of output DataFrames keyed by short table name.
Spark orchestration (reading silver Delta tables, writing foundation Delta
tables) lives in the corresponding ``jobs/run_foundation_<name>.py`` script.

This ABC is intentionally loose — each engine is free to declare its own
``run`` signature because input cardinalities differ (terrain is static;
climatology takes a historical series; forecast takes an ensemble bundle).
"""

from __future__ import annotations

from abc import ABC


class FoundationEnginePipeline(ABC):
    """Marker base class for foundation engine pipelines."""

    #: Short, stable engine identifier (e.g., ``"terrain"``).
    name: str = ""

    #: Semver or git-hash string written into every output row's ``model_version``.
    model_version: str = "0.0.0"
