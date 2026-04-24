"""Data dictionary generation from schema registry."""

from __future__ import annotations

import pandas as pd
from pyspark.sql.types import StructType

from hazard_platform.schemas._registry import get_all_schemas


def generate_data_dictionary() -> pd.DataFrame:
    """Generate a data dictionary from all registered schemas.

    Returns:
        DataFrame with columns: layer, table, column_name, data_type, nullable.
    """
    records = []
    schemas = get_all_schemas()

    for key, schema in sorted(schemas.items()):
        layer, table = key.split(".", 1)
        for field_def in schema.fields:
            records.append({
                "layer": layer,
                "table": table,
                "column_name": field_def.name,
                "data_type": str(field_def.dataType),
                "nullable": field_def.nullable,
            })

    return pd.DataFrame(records)


def schema_to_markdown(layer: str, table: str, schema: StructType) -> str:
    """Convert a PySpark schema to a markdown table.

    Args:
        layer: Medallion layer name.
        table: Table name.
        schema: PySpark StructType schema.

    Returns:
        Markdown-formatted table string.
    """
    lines = [
        f"## {layer}.{table}",
        "",
        "| Column | Type | Nullable |",
        "|--------|------|----------|",
    ]
    for field_def in schema.fields:
        nullable = "Yes" if field_def.nullable else "No"
        lines.append(f"| {field_def.name} | {field_def.dataType} | {nullable} |")
    lines.append("")
    return "\n".join(lines)


def generate_full_data_dictionary_markdown() -> str:
    """Generate a complete markdown data dictionary for all schemas.

    Returns:
        Full markdown document with all schema tables.
    """
    schemas = get_all_schemas()
    sections = ["# Data Dictionary\n"]

    current_layer = ""
    for key in sorted(schemas.keys()):
        layer, table = key.split(".", 1)
        if layer != current_layer:
            sections.append(f"\n# {layer.title()} Layer\n")
            current_layer = layer
        sections.append(schema_to_markdown(layer, table, schemas[key]))

    return "\n".join(sections)
