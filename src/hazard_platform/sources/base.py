"""Abstract base for real-data source readers."""

from __future__ import annotations

import datetime as _dt
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd

from hazard_platform.orchestration.state_bbox import StateBBox
from hazard_platform.sources.cache import SourceCache

logger = logging.getLogger(__name__)


@dataclass
class ReadRequest:
    """One read request: state + time window + variables."""

    state: StateBBox
    start: _dt.date
    end: _dt.date
    variables: tuple[str, ...] | None = None


class SourceReader(ABC):
    """Common contract for every real-data source reader.

    Subclasses implement :meth:`_fetch` to do the actual download (HTTP /
    THREDDS / STAC / SDA REST) and :meth:`_to_long_frame` to return a long
    canonical pandas frame the foundation engines can consume.
    """

    #: Short slug used as cache subdirectory + provenance stamp.
    source_name: str = "unknown"

    def __init__(self, cache: SourceCache | None = None) -> None:
        self.cache = cache or SourceCache.from_env()

    def read(self, request: ReadRequest) -> pd.DataFrame:
        """Fetch (with cache) and return the canonical long frame."""
        logger.info(
            "%s: %s %s..%s vars=%s",
            self.source_name, request.state.code,
            request.start, request.end, request.variables,
        )
        cached = self._fetch(request)
        frame = self._to_long_frame(cached, request)
        if "source" not in frame.columns:
            frame["source"] = self.source_name
        return frame

    @abstractmethod
    def _fetch(self, request: ReadRequest):
        """Download (or load from cache) the raw artefact."""

    @abstractmethod
    def _to_long_frame(self, artefact, request: ReadRequest) -> pd.DataFrame:
        """Convert the raw artefact to the canonical long frame."""
