"""Databricks / CLI entrypoint for the Terrain foundation engine.

TODO: Phase B1 implementation — wire config loader, Spark session, pipeline.run.
"""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    """Run the terrain foundation pipeline."""
    raise NotImplementedError("Phase B1: implement terrain job entrypoint")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
