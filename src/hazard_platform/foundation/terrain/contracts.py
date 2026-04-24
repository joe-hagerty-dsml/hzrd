"""Register ``foundation.terrain_*`` tables in the schema registry on import."""

from __future__ import annotations

from hazard_platform.foundation.terrain.schemas import TABLE_SCHEMAS
from hazard_platform.schemas._registry import register

for _name, _schema in TABLE_SCHEMAS.items():
    register("foundation", _name, _schema)
