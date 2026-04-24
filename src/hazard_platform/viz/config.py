"""Visualization configuration and style management."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np


# ── Hazard-specific color palettes ──────────────────────────────────────────

WIND_PALETTE = {
    "primary": "#1B4F72",
    "low": "#AED6F1",
    "moderate": "#5DADE2",
    "high": "#2E86C1",
    "severe": "#1B4F72",
    "extreme": "#0B2F4F",
    "cmap": "YlGnBu",
}

SOIL_PALETTE = {
    "primary": "#784212",
    "dry": "#F5CBA7",
    "moderate": "#EB984E",
    "wet": "#CA6F1E",
    "saturated": "#784212",
    "extreme": "#4A2811",
    "cmap": "YlOrBr",
}

CORROSION_PALETTE = {
    "primary": "#922B21",
    "C1": "#FADBD8",
    "C2": "#F5B7B1",
    "C3": "#EC7063",
    "C4": "#CB4335",
    "C5": "#922B21",
    "CX": "#641E16",
    "cmap": "YlOrRd",
}

THERMAL_PALETTE = {
    "primary": "#B03A2E",
    "extreme_cold": "#2471A3",
    "cold": "#5DADE2",
    "moderate": "#F9E79F",
    "warm": "#E67E22",
    "hot": "#CB4335",
    "extreme_hot": "#7B241C",
    "cmap": "RdYlBu_r",
}

HAZARD_PALETTES = {
    "wind": WIND_PALETTE,
    "soil": SOIL_PALETTE,
    "corrosion": CORROSION_PALETTE,
    "thermal": THERMAL_PALETTE,
}


def get_hazard_cmap(
    hazard_type: str,
    n_levels: int = 256,
) -> mcolors.Colormap:
    """Get a matplotlib colormap for a hazard type.

    Args:
        hazard_type: One of 'wind', 'soil', 'corrosion', 'thermal'.
        n_levels: Number of color levels.

    Returns:
        Matplotlib colormap.
    """
    palette = HAZARD_PALETTES.get(hazard_type, WIND_PALETTE)
    return plt.get_cmap(palette["cmap"], n_levels)


def make_diverging_cmap(
    hazard_type: str,
) -> mcolors.Colormap:
    """Create a diverging colormap centered at zero (for anomalies).

    Args:
        hazard_type: Hazard type for styling.

    Returns:
        Diverging colormap.
    """
    return plt.get_cmap("RdBu_r")


@dataclass
class VizConfig:
    """Visualization configuration."""

    figure_dpi: int = 150
    figure_width: float = 12.0
    figure_height: float = 8.0
    font_family: str = "DejaVu Sans"
    title_fontsize: int = 14
    label_fontsize: int = 11
    tick_fontsize: int = 9
    colorbar_fontsize: int = 10
    map_zoom: int = 11
    map_center_lat: float = 41.55
    map_center_lon: float = -71.50
    animation_fps: int = 4
    animation_dpi: int = 100
    raster_resolution_m: float = 330.0
    vector_scale: float = 30.0
    vector_width: float = 0.003
    output_format: Literal["png", "svg", "pdf"] = "png"
    style: str = "seaborn-v0_8-whitegrid"


# ── Scientific formatting ───────────────────────────────────────────────────

UNIT_LABELS = {
    "temperature_c": "Temperature (°C)",
    "temperature_mean_c": "Mean Temperature (°C)",
    "temperature_min_c": "Min Temperature (°C)",
    "temperature_max_c": "Max Temperature (°C)",
    "precipitation_mm": "Precipitation (mm)",
    "wind_speed_mps": "Wind Speed (m/s)",
    "gust_speed_mps": "Gust Speed (m/s)",
    "dynamic_pressure_pa": "Dynamic Pressure (Pa)",
    "saturation_ratio": "Saturation Ratio",
    "soil_moisture_mm": "Soil Moisture (mm)",
    "chloride_loading": "Chloride Loading (mg/m²/day)",
    "sulfur_loading": "Sulfur Loading (mg/m²/day)",
    "time_of_wetness": "Time of Wetness (fraction)",
    "corrosion_baseline": "Corrosion Baseline Index",
    "diurnal_range_c": "Diurnal Range (°C)",
    "hdd": "Heating Degree Days (°C·day)",
    "cdd": "Cooling Degree Days (°C·day)",
    "solar_thermal_loading": "Solar Thermal Loading",
    "radiation_wm2": "Radiation (W/m²)",
    "vpd_kpa": "VPD (kPa)",
    "relative_humidity_pct": "Relative Humidity (%)",
    "hazard_index": "Hazard Index",
    "anomaly": "Anomaly",
    "percentile": "Percentile Rank",
    "marine_exposure_index": "Marine Exposure Index",
    "distance_to_coast_km": "Distance to Coast (km)",
}


def get_label(column_name: str) -> str:
    """Get human-readable label for a column name.

    Args:
        column_name: DataFrame column name.

    Returns:
        Formatted label string.
    """
    if column_name in UNIT_LABELS:
        return UNIT_LABELS[column_name]
    return column_name.replace("_", " ").title()


def apply_science_style(cfg: VizConfig | None = None) -> None:
    """Apply scientific publication-quality matplotlib style.

    Args:
        cfg: Visualization configuration.
    """
    cfg = cfg or VizConfig()
    try:
        plt.style.use(cfg.style)
    except OSError:
        plt.style.use("ggplot")

    plt.rcParams.update({
        "figure.dpi": cfg.figure_dpi,
        "figure.figsize": (cfg.figure_width, cfg.figure_height),
        "font.family": cfg.font_family,
        "font.size": cfg.label_fontsize,
        "axes.titlesize": cfg.title_fontsize,
        "axes.labelsize": cfg.label_fontsize,
        "xtick.labelsize": cfg.tick_fontsize,
        "ytick.labelsize": cfg.tick_fontsize,
        "legend.fontsize": cfg.tick_fontsize,
        "figure.constrained_layout.use": True,
    })
