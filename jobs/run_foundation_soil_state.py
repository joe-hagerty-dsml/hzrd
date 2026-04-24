"""Databricks / CLI entrypoint for the Soil Physical State foundation engine.

TODO: Phase B8 implementation.
"""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    """Run the soil physical state foundation pipeline."""
    raise NotImplementedError("Phase B8: implement soil state job entrypoint")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
