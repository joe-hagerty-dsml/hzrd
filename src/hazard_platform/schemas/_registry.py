"""Schema registry for managing PySpark StructType schemas across medallion layers."""

from __future__ import annotations

from pyspark.sql.types import StructType

_SCHEMAS: dict[str, StructType] = {}


def register(layer: str, name: str, schema: StructType) -> StructType:
    """Register a PySpark schema for a given layer and table name.

    Args:
        layer: Medallion layer name (bronze, silver, gold).
        name: Table name within the layer.
        schema: PySpark StructType schema definition.

    Returns:
        The registered schema (pass-through for convenience).

    Raises:
        ValueError: If the schema key is already registered.
    """
    key = f"{layer}.{name}"
    if key in _SCHEMAS:
        raise ValueError(f"Schema '{key}' is already registered")
    _SCHEMAS[key] = schema
    return schema


def get_schema(layer: str, name: str) -> StructType:
    """Retrieve a registered schema by layer and table name.

    Args:
        layer: Medallion layer name.
        name: Table name within the layer.

    Returns:
        The registered PySpark StructType schema.

    Raises:
        KeyError: If the schema key is not registered.
    """
    key = f"{layer}.{name}"
    if key not in _SCHEMAS:
        raise KeyError(f"Schema '{key}' not found. Available: {list(_SCHEMAS.keys())}")
    return _SCHEMAS[key]


def list_schemas(layer: str | None = None) -> list[str]:
    """List all registered schema keys, optionally filtered by layer.

    Args:
        layer: Optional layer name to filter by.

    Returns:
        List of schema keys matching the filter.
    """
    if layer is None:
        return sorted(_SCHEMAS.keys())
    prefix = f"{layer}."
    return sorted(k for k in _SCHEMAS if k.startswith(prefix))


def get_all_schemas() -> dict[str, StructType]:
    """Return a copy of all registered schemas.

    Returns:
        Dictionary mapping schema keys to StructType definitions.
    """
    return dict(_SCHEMAS)
