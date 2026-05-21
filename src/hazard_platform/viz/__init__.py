"""Visualization module for hazard platform.

Two surfaces:

- **Static** (matplotlib): scientific charts, spatial maps, temporal
  animations, 3D visualizations, vector fields, and raster outputs.
  Best for reports, paper figures, and CI-generated artefacts.

- **Interactive** (Plotly): pan / zoom / hover / click figures that
  display inline in Jupyter notebooks and serialize to embeddable HTML
  for Reflex / Dash / FastAPI / static `.html` files. See
  :mod:`hazard_platform.viz.interactive`.
"""

from hazard_platform.viz import interactive
from hazard_platform.viz.interactive import (
    choropleth,
    climatology_overlay,
    component_breakdown,
    distribution,
    figure_to_html,
    figure_to_iframe_html,
    h3_cells_to_geojson,
    hazard_dashboard,
    multi_hazard_compare,
    time_series,
)
from hazard_platform.viz.raster import RasterExporter
from hazard_platform.viz.scientific import ScientificPlotter
from hazard_platform.viz.spatial_maps import SpatialMapper
from hazard_platform.viz.temporal_animation import TemporalAnimator
from hazard_platform.viz.three_d import ThreeDVisualizer
from hazard_platform.viz.vector_fields import VectorFieldPlotter

__all__ = [
    # Static (matplotlib)
    "ScientificPlotter",
    "SpatialMapper",
    "TemporalAnimator",
    "ThreeDVisualizer",
    "VectorFieldPlotter",
    "RasterExporter",
    # Interactive (Plotly)
    "interactive",
    "choropleth",
    "time_series",
    "component_breakdown",
    "distribution",
    "climatology_overlay",
    "multi_hazard_compare",
    "hazard_dashboard",
    "figure_to_html",
    "figure_to_iframe_html",
    "h3_cells_to_geojson",
]
