"""Configuration loading utilities."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Union

import yaml

from hazard_platform.config.models import (
    BronzePipelineConfig,
    CatalogConfig,
    DomainConfig,
    GoldPipelineConfig,
    SilverPipelineConfig,
    WindSupportConfig,
)
from hazard_platform.features.corrosion_support.config import (
    ChemistryMappingsConfig,
    CorrosionSupportConfig,
)

PipelineConfig = Union[BronzePipelineConfig, SilverPipelineConfig, GoldPipelineConfig]

_ENV_VAR_PATTERN = re.compile(r"\$\{(\w+)(?::([^}]*))?\}")


def _interpolate_env_vars(value: str) -> str:
    """Replace ${VAR} or ${VAR:default} patterns with environment variable values.

    Args:
        value: String potentially containing environment variable references.

    Returns:
        String with environment variables resolved.

    Raises:
        ValueError: If a referenced env var is not set and has no default.
    """

    def replacer(match: re.Match) -> str:  # type: ignore[type-arg]
        var_name = match.group(1)
        default = match.group(2)
        env_val = os.environ.get(var_name)
        if env_val is not None:
            return env_val
        if default is not None:
            return default
        raise ValueError(
            f"Environment variable '{var_name}' is not set and no default provided"
        )

    return _ENV_VAR_PATTERN.sub(replacer, value)


def _interpolate_recursive(obj: object) -> object:
    """Recursively interpolate environment variables in a config structure.

    Args:
        obj: Config structure (dict, list, or scalar).

    Returns:
        Structure with all string values interpolated.
    """
    if isinstance(obj, str):
        return _interpolate_env_vars(obj)
    if isinstance(obj, dict):
        return {k: _interpolate_recursive(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_interpolate_recursive(item) for item in obj]
    return obj


def _load_yaml(path: Path) -> dict:  # type: ignore[type-arg]
    """Load and parse a YAML file with environment variable interpolation.

    Args:
        path: Path to the YAML file.

    Returns:
        Parsed and interpolated configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        yaml.YAMLError: If the file contains invalid YAML.
    """
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(path) as f:
        raw = yaml.safe_load(f)
    if raw is None:
        raise ValueError(f"Configuration file is empty: {path}")
    return _interpolate_recursive(raw)  # type: ignore[return-value]


def load_domain_config(path: Path | str) -> DomainConfig:
    """Load and validate a domain configuration file.

    Args:
        path: Path to the domain YAML configuration file.

    Returns:
        Validated DomainConfig instance.
    """
    path = Path(path)
    data = _load_yaml(path)
    if "domain" in data:
        data = data["domain"]
    return DomainConfig.model_validate(data)


def load_pipeline_config(path: Path | str, layer: str) -> PipelineConfig:
    """Load and validate a pipeline configuration file.

    Args:
        path: Path to the pipeline YAML configuration file.
        layer: Medallion layer name ('bronze', 'silver', or 'gold').

    Returns:
        Validated pipeline configuration for the specified layer.

    Raises:
        ValueError: If layer is not a valid medallion layer name.
    """
    path = Path(path)
    data = _load_yaml(path)

    if layer in data:
        data = data[layer]

    config_map: dict[str, type] = {
        "bronze": BronzePipelineConfig,
        "silver": SilverPipelineConfig,
        "gold": GoldPipelineConfig,
    }
    if layer not in config_map:
        raise ValueError(f"Unknown layer '{layer}'. Must be one of: {list(config_map.keys())}")

    return config_map[layer].model_validate(data)


def load_wind_support_config(path: Path | str) -> WindSupportConfig:
    """Load and validate a wind support configuration file.

    Args:
        path: Path to the wind support YAML configuration file.

    Returns:
        Validated WindSupportConfig instance.
    """
    path = Path(path)
    data = _load_yaml(path)
    if "wind_support" in data:
        data = data["wind_support"]
    return WindSupportConfig.model_validate(data)


def load_corrosion_support_config(path: Path | str) -> CorrosionSupportConfig:
    """Load and validate a corrosion support configuration file.

    Args:
        path: Path to the corrosion support YAML configuration file.

    Returns:
        Validated CorrosionSupportConfig instance.
    """
    path = Path(path)
    data = _load_yaml(path)
    if "corrosion_support" in data:
        data = data["corrosion_support"]
    return CorrosionSupportConfig.model_validate(data)


def load_chemistry_mappings_config(path: Path | str) -> ChemistryMappingsConfig:
    """Load and validate a chemistry mappings configuration file.

    Args:
        path: Path to the chemistry mappings YAML configuration file.

    Returns:
        Validated ChemistryMappingsConfig instance.
    """
    path = Path(path)
    data = _load_yaml(path)
    if "chemistry_mappings" in data:
        data = data["chemistry_mappings"]
    return ChemistryMappingsConfig.model_validate(data)


def load_catalog_config(path: Path | str) -> CatalogConfig:
    """Load and validate a catalog configuration file.

    Args:
        path: Path to the catalog YAML configuration file.

    Returns:
        Validated CatalogConfig instance.
    """
    path = Path(path)
    data = _load_yaml(path)
    if "catalog" in data:
        data = data["catalog"]
    return CatalogConfig.model_validate(data)
