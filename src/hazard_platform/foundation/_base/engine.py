"""Abstract base for the pure-Python core of a foundational engine.

Engine cores take numpy/pandas inputs and return numpy/pandas outputs. They
contain no Spark dependency and are independently unit-testable.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class FoundationEngine(ABC):
    """Pure-Python engine core.

    Subclasses implement ``run`` against in-memory structures only (numpy,
    pandas, xarray). Spark orchestration lives in
    :class:`~hazard_platform.foundation._base.pipeline.FoundationEnginePipeline`.
    """

    #: Short, stable engine identifier (e.g., ``"terrain"``).
    name: str = ""

    #: Semver or git-hash string written into every output row's ``model_version``.
    model_version: str = "0.0.0"

    @abstractmethod
    def run(self, inputs: Any) -> Any:
        """Execute engine math.

        Args:
            inputs: Engine-specific input bundle.

        Returns:
            Engine-specific output bundle keyed by output-table name.
        """
        raise NotImplementedError
