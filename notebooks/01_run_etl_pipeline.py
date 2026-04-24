# Databricks notebook source
# MAGIC %md
# MAGIC # 01 - Run ETL Pipeline
# MAGIC
# MAGIC Runs the full medallion ETL pipeline:
# MAGIC 1. Read bronze tables
# MAGIC 2. Harmonize to silver (spatial H3 + temporal alignment)
# MAGIC 3. Join to gold source-support table

# COMMAND ----------

from hazard_platform.config.loader import load_catalog_config, load_domain_config
from hazard_platform.catalog import create_publisher
from hazard_platform.etl import get_or_create_spark
from hazard_platform.etl.silver.harmonizers import (
    create_coast_harmonizer,
    create_landcover_harmonizer,
    create_marine_harmonizer,
    create_soils_harmonizer,
    create_terrain_harmonizer,
)
from hazard_platform.etl.gold.source_support import GoldSourceSupportBuilder
from hazard_platform.quality.checks import run_quality_checks

# COMMAND ----------

config = load_domain_config("configs/domain/rhode_island.yaml")
cat_config = load_catalog_config("configs/catalog/unity_catalog.yaml")

spark_session = get_or_create_spark()
publisher = create_publisher(cat_config, spark_session)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Silver Harmonization

# COMMAND ----------

harmonizers = {
    "terrain": create_terrain_harmonizer(spark_session),
    "soils": create_soils_harmonizer(spark_session),
    "landcover": create_landcover_harmonizer(spark_session),
    "coast": create_coast_harmonizer(spark_session),
    "marine": create_marine_harmonizer(spark_session),
}

silver_dfs = {}
for name, harmonizer in harmonizers.items():
    bronze_df = publisher.read(name, "bronze")
    silver_df = harmonizer.harmonize(bronze_df, is_mock=True)
    publisher.publish(silver_df, name, "silver")
    silver_dfs[name] = silver_df
    print(f"Silver {name}: {silver_df.count()} rows")

# COMMAND ----------

for name, df in silver_dfs.items():
    report = run_quality_checks(
        df, table_name=name, layer="silver",
        not_null_columns=["h3_index_res9", "centroid_lat", "centroid_lon"],
        unique_columns=["h3_index_res9"] if name != "marine" else ["h3_index_res9", "valid_from"],
    )
    print(report.summary)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Gold Source-Support Table

# COMMAND ----------

gold_builder = GoldSourceSupportBuilder(spark_session)
gold_df = gold_builder.build(
    silver_terrain=silver_dfs["terrain"],
    silver_soils=silver_dfs["soils"],
    silver_landcover=silver_dfs["landcover"],
    silver_coast=silver_dfs["coast"],
    silver_marine=silver_dfs.get("marine"),
)

publisher.publish(gold_df, "source_support", "gold", partition_by=["h3_res7"])
print(f"Gold source_support: {gold_df.count()} rows")

# COMMAND ----------

gold_report = run_quality_checks(
    gold_df, table_name="source_support", layer="gold",
    not_null_columns=["h3_index_res9", "centroid_lat", "centroid_lon", "elevation_m"],
    range_checks={
        "elevation_m": (0, 300),
        "slope_deg": (0, 45),
        "distance_to_coast_km": (0, 60),
    },
)
print(gold_report.summary)
for r in gold_report.results:
    print(f"  {r.check_name}: {'PASS' if r.passed else 'FAIL'} - {r.message}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Data Dictionary

# COMMAND ----------

import hazard_platform.schemas.bronze  # noqa: F401
import hazard_platform.schemas.silver  # noqa: F401
import hazard_platform.schemas.gold  # noqa: F401
from hazard_platform.quality.data_dictionary import generate_data_dictionary

dd = generate_data_dictionary()
display(spark_session.createDataFrame(dd))
