"""Databricks / CLI entrypoint for the Hydrology foundation engine.

TODO: Phase B7 implementation.
"""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    """Run the hydrology foundation pipeline."""
    raise NotImplementedError("Phase B7: implement hydrology job entrypoint")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
