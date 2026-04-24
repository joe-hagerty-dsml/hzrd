"""Databricks / CLI entrypoint for the Energy Balance foundation engine.

TODO: Phase B4 implementation.
"""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    """Run the energy balance foundation pipeline."""
    raise NotImplementedError("Phase B4: implement energy balance job entrypoint")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
