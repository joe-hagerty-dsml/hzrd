# Hazard Platform

Physics-first spatio-temporal hazard modeling platform for utility infrastructure.

## Architecture

- **Medallion layers**: Bronze (raw) -> Silver (harmonized) -> Gold (analysis-ready)
- **Spatial**: H3 hexagonal grid at resolution 9 (~330m)
- **Temporal**: Daily canonical resolution with rolling windows
- **Config-driven**: YAML configurations validated by Pydantic

## Quick Start

```bash
pip install -e ".[dev]"
hazard-platform generate-mocks --domain-config configs/domain/rhode_island.yaml --catalog-config configs/catalog/local.yaml
pytest tests/unit/ -v
```
