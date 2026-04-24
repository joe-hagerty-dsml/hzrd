# Databricks notebook source
# MAGIC %md
# MAGIC # 00 - Generate Mock Data
# MAGIC
# MAGIC Generates synthetic environmental datasets for Rhode Island:
# MAGIC - Terrain (elevation, slope, aspect)
# MAGIC - Soils (SSURGO-like properties)
# MAGIC - Land cover (NLCD-like classifications)
# MAGIC - Coastal distance and exposure
# MAGIC - Marine conditions (time series)

# COMMAND ----------

import datetime

from hazard_platform.config.loader import load_catalog_config, load_domain_config
from hazard_platform.catalog import create_publisher
from hazard_platform.etl import get_or_create_spark
from hazard_platform.etl.bronze.ingestors import (
    create_coast_ingestor,
    create_landcover_ingestor,
    create_marine_ingestor,
    create_soils_ingestor,
    create_terrain_ingestor,
)
from hazard_platform.mock import (
    generate_mock_coast,
    generate_mock_landcover,
    generate_mock_marine,
    generate_mock_soils,
    generate_mock_terrain,
)
from hazard_platform.spatial.domain import build_domain_grid

# COMMAND ----------

DOMAIN_CONFIG_PATH = "configs/domain/rhode_island.yaml"
CATALOG_CONFIG_PATH = "configs/catalog/unity_catalog.yaml"

config = load_domain_config(DOMAIN_CONFIG_PATH)
cat_config = load_catalog_config(CATALOG_CONFIG_PATH)

print(f"Domain: {config.name}")
print(f"H3 Resolution: {config.h3_resolution}")

# COMMAND ----------

grid = build_domain_grid(config)
print(f"Domain grid: {len(grid)} H3 cells at resolution {config.h3_resolution}")

# COMMAND ----------

terrain_df = generate_mock_terrain(grid, config)
soils_df = generate_mock_soils(grid, config)
landcover_df = generate_mock_landcover(grid, config)
coast_df = generate_mock_coast(grid, config)

print(f"Terrain: {len(terrain_df)} rows")
print(f"Soils: {len(soils_df)} rows")
print(f"Landcover: {len(landcover_df)} rows")
print(f"Coast: {len(coast_df)} rows")

# COMMAND ----------

marine_df = generate_mock_marine(
    grid, config,
    start_date=datetime.date(2023, 1, 1),
    end_date=datetime.date(2023, 1, 31),
)
print(f"Marine: {len(marine_df)} rows")

# COMMAND ----------

spark_session = get_or_create_spark()
publisher = create_publisher(cat_config, spark_session)

ingestors = {
    "terrain": (create_terrain_ingestor(spark_session), terrain_df),
    "soils": (create_soils_ingestor(spark_session), soils_df),
    "landcover": (create_landcover_ingestor(spark_session), landcover_df),
    "coast": (create_coast_ingestor(spark_session), coast_df),
    "marine": (create_marine_ingestor(spark_session), marine_df),
}

for name, (ingestor, pdf) in ingestors.items():
    bronze_df = ingestor.ingest_from_pandas(pdf, source_file=f"mock_{name}")
    table_path = publisher.publish(bronze_df, name, "bronze")
    print(f"Published bronze.{name} -> {table_path}")
