"""File cache for source-data readers.

Readers persist their downloaded NetCDF / GeoTIFF / JSON payloads under
``HZRD_CACHE_DIR`` (default ``$XDG_CACHE_HOME/hzrd`` or ``./.hzrd-cache``).
The cache key is a deterministic hash of the request parameters
(source-name, bbox, date range, variable, …) so re-running the same state
+ window is a no-op after the first call.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def default_cache_dir() -> Path:
    """Return the configured cache root, honouring ``HZRD_CACHE_DIR``."""
    env = os.environ.get("HZRD_CACHE_DIR")
    if env:
        return Path(env)
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "hzrd"


@dataclass
class SourceCache:
    """A directory-based cache keyed by request parameters."""

    root: Path

    @classmethod
    def from_env(cls) -> SourceCache:
        return cls(root=default_cache_dir())

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, source: str, key: dict[str, Any], suffix: str) -> Path:
        """Return a stable cache path for ``(source, key, suffix)``."""
        digest = hashlib.sha1(
            json.dumps(key, sort_keys=True, default=str).encode()
        ).hexdigest()[:16]
        sub = self.root / source
        sub.mkdir(parents=True, exist_ok=True)
        return sub / f"{digest}.{suffix.lstrip('.')}"

    def has(self, path: Path) -> bool:
        return path.exists() and path.stat().st_size > 0
