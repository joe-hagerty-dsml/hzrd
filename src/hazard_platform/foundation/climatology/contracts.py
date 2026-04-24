"""Register climatology/anomaly/event tables in the schema registry on import."""

from __future__ import annotations

from hazard_platform.foundation.climatology.schemas import TABLE_SCHEMAS
from hazard_platform.schemas._registry import register

for _name, _schema in TABLE_SCHEMAS.items():
    register("foundation", _name, _schema)
