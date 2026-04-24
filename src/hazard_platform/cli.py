"""Command-line interface for the hazard platform."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import click

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


@click.group()
@click.version_option(package_name="hazard-platform")
def main() -> None:
    """Hazard Platform CLI for spatio-temporal hazard modeling."""


@main.command()
@click.option("--domain-config", type=click.Path(exists=True), required=True)
@click.option("--catalog-config", type=click.Path(exists=True), required=True)
@click.option("--output-dir", type=click.Path(), default="./output")
def generate_mocks(domain_config: str, catalog_config: str, output_dir: str) -> None:
    """Generate mock datasets for all sources."""
    import datetime

    from hazard_platform.config.loader import load_domain_config
    from hazard_platform.mock import (
        generate_mock_coast,
        generate_mock_landcover,
        generate_mock_marine,
        generate_mock_soils,
        generate_mock_terrain,
    )
    from hazard_platform.spatial.domain import build_domain_grid

    config = load_domain_config(domain_config)
    grid = build_domain_grid(config)
    logger.info("Domain grid: %d H3 cells at resolution %d", len(grid), config.h3_resolution)

    output = Path(output_dir) / "raw"
    output.mkdir(parents=True, exist_ok=True)

    generators = {
        "terrain": generate_mock_terrain,
        "soils": generate_mock_soils,
        "landcover": generate_mock_landcover,
        "coast": generate_mock_coast,
    }

    for name, gen_func in generators.items():
        logger.info("Generating mock %s data...", name)
        df = gen_func(grid, config)
        out_path = output / name
        out_path.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_path / "data.parquet", index=False)
        logger.info("  -> %s: %d rows written", name, len(df))

    logger.info("Generating mock marine data (1 month subset)...")
    marine_df = generate_mock_marine(
        grid, config,
        start_date=datetime.date(2023, 1, 1),
        end_date=datetime.date(2023, 1, 31),
    )
    marine_path = output / "marine"
    marine_path.mkdir(parents=True, exist_ok=True)
    marine_df.to_parquet(marine_path / "data.parquet", index=False)
    logger.info("  -> marine: %d rows written", len(marine_df))

    logger.info("Mock data generation complete.")


@main.command()
@click.option("--domain-config", type=click.Path(exists=True), required=True)
@click.option("--bronze-config", type=click.Path(exists=True), required=True)
@click.option("--silver-config", type=click.Path(exists=True), required=True)
@click.option("--gold-config", type=click.Path(exists=True), required=True)
@click.option("--catalog-config", type=click.Path(exists=True), required=True)
def run_etl(
    domain_config: str,
    bronze_config: str,
    silver_config: str,
    gold_config: str,
    catalog_config: str,
) -> None:
    """Run the full ETL pipeline (bronze -> silver -> gold)."""
    from hazard_platform.catalog import create_publisher
    from hazard_platform.config.loader import (
        load_catalog_config,
        load_domain_config,
        load_pipeline_config,
    )
    from hazard_platform.etl import get_or_create_spark
    from hazard_platform.etl.bronze.ingestors import (
        create_coast_ingestor,
        create_landcover_ingestor,
        create_marine_ingestor,
        create_soils_ingestor,
        create_terrain_ingestor,
    )
    from hazard_platform.etl.gold.source_support import GoldSourceSupportBuilder
    from hazard_platform.etl.silver.harmonizers import (
        create_coast_harmonizer,
        create_landcover_harmonizer,
        create_marine_harmonizer,
        create_soils_harmonizer,
        create_terrain_harmonizer,
    )

    try:
        load_domain_config(domain_config)
        cat_config = load_catalog_config(catalog_config)
        bronze_cfg = load_pipeline_config(bronze_config, "bronze")

        spark = get_or_create_spark()
        publisher = create_publisher(cat_config, spark)

        ingestor_factories = {
            "terrain": create_terrain_ingestor,
            "soils": create_soils_ingestor,
            "landcover": create_landcover_ingestor,
            "coast": create_coast_ingestor,
            "marine": create_marine_ingestor,
        }
        harmonizer_factories = {
            "terrain": create_terrain_harmonizer,
            "soils": create_soils_harmonizer,
            "landcover": create_landcover_harmonizer,
            "coast": create_coast_harmonizer,
            "marine": create_marine_harmonizer,
        }

        silver_dfs = {}
        for source in ["terrain", "soils", "landcover", "coast", "marine"]:
            logger.info("=== Bronze: %s ===", source)
            ingestor = ingestor_factories[source](spark)
            source_cfg = bronze_cfg.sources[source]
            bronze_df = ingestor.ingest_from_path(source_cfg.input_path, source_cfg.file_format)
            publisher.publish(bronze_df, source, "bronze", mode=source_cfg.write_mode)

            logger.info("=== Silver: %s ===", source)
            harmonizer = harmonizer_factories[source](spark)
            silver_df = harmonizer.harmonize(bronze_df)
            publisher.publish(silver_df, source, "silver")
            silver_dfs[source] = silver_df

        logger.info("=== Gold: source_support ===")
        gold_builder = GoldSourceSupportBuilder(spark)
        gold_df = gold_builder.build(
            silver_terrain=silver_dfs["terrain"],
            silver_soils=silver_dfs["soils"],
            silver_landcover=silver_dfs["landcover"],
            silver_coast=silver_dfs["coast"],
            silver_marine=silver_dfs.get("marine"),
        )
        publisher.publish(gold_df, "source_support", "gold")
        logger.info("ETL pipeline complete.")
    except Exception as exc:
        logger.error("ETL pipeline failed: %s", exc)
        raise SystemExit(1) from exc


@main.command()
def data_dictionary() -> None:
    """Generate and print the data dictionary."""
    import hazard_platform.schemas.bronze  # noqa: F401
    import hazard_platform.schemas.gold  # noqa: F401
    import hazard_platform.schemas.silver  # noqa: F401
    from hazard_platform.quality.data_dictionary import generate_full_data_dictionary_markdown

    click.echo(generate_full_data_dictionary_markdown())


if __name__ == "__main__":
    main()
