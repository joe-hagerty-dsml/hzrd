"""Mass / area conservation checks (skeleton).

TODO: implement validate_mass_conservation(before, after, variable) for
precipitation totals when downscaling lands.
"""

from __future__ import annotations


def validate_mass_conservation(before, after, *, variable: str, tol: float = 1e-3) -> bool:
    raise NotImplementedError("foundation/resolution/conservation.validate_mass_conservation: TODO")
