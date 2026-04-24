"""Databricks / CLI entrypoint for the Climatology foundation engine.

TODO: Phase B2 implementation.
"""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    """Run the climatology foundation pipeline."""
    raise NotImplementedError("Phase B2: implement climatology job entrypoint")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
