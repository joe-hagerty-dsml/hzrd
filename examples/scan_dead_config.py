"""Hazard config fields that the hazard's own package never names.

A pydantic field that nothing reads is a knob that looks authoritative,
is often set in a shipped YAML, and does nothing. This repository has
paid for that twice: a commit edited a config whose ``recompute=False``
meant the code never ran, and the config-sensitivity sweep measured
``ice``'s freezing-rain window and efficiency Gaussian at exactly zero
span moving zero columns - because the live copies belong to
``features.ice_support.config`` while the hazard re-declared them with
identical defaults and ``configs/hazards/ice_model.yaml`` set the dead
ones.

Run it to triage. A name here is a CANDIDATE, not a verdict: a field can
be read by a foundation helper that receives the whole config section,
and that shows up as unnamed in the hazard package. Check the section
column before deleting anything.

    python examples/scan_dead_config.py
"""

from __future__ import annotations

import importlib
import pathlib
import re

from pydantic import BaseModel

HAZARDS = [
    p.name for p in sorted(pathlib.Path("src/hazard_platform/hazards").iterdir())
    if p.is_dir() and (p / "config.py").exists()
]


def leaves(model: type[BaseModel], prefix: str = "") -> object:
    """Yield ``(dotted path, leaf name)`` for every scalar field."""
    for name, field in model.model_fields.items():
        ann = field.annotation
        if isinstance(ann, type) and issubclass(ann, BaseModel):
            yield from leaves(ann, f"{prefix}{name}.")
        else:
            yield f"{prefix}{name}", name


def main() -> int:
    """Print every candidate dead field, hazard by hazard."""
    total = dead_total = 0
    for hazard in HAZARDS:
        camel = "".join(part.title() for part in hazard.split("_"))
        mod = importlib.import_module(f"hazard_platform.hazards.{hazard}.config")
        cls = getattr(mod, f"{camel}HazardModelConfig", None)
        if cls is None:
            print(f"{hazard}: no {camel}HazardModelConfig, skipped")
            continue
        src = "\n".join(
            f.read_text()
            for f in pathlib.Path(f"src/hazard_platform/hazards/{hazard}").rglob("*.py")
            if f.name != "config.py"
        )
        dead = []
        for path, leaf in leaves(cls):
            total += 1
            if not re.search(rf"\b{re.escape(leaf)}\b", src):
                dead.append(path)
        dead_total += len(dead)
        if dead:
            print(f"{hazard}: {len(dead)} candidate(s)")
            for path in dead:
                print(f"    {path}")
    print(
        f"\n{dead_total} candidates of {total} config leaves "
        f"across {len(HAZARDS)} hazards",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
