"""Mock utility-network assets for hazard-exposure demonstrations.

Generates realistic synthetic GIS for an electric-utility service territory
covering Rhode Island (but the generators scale to any bounding box):

* **Substations** — point features with capacity, voltage class
* **Poles**      — point features along line corridors (street + rural mix)
* **Conductors** — line features (spans between poles) with conductor class,
  voltage, span-azimuth
* **Equipment**  — transformers, switches, regulators co-located with poles

All outputs are pandas DataFrames with ``latitude/longitude`` columns and
(when attached via :func:`attach_h3_index`) the canonical ``h3_index_res9``
key so they can join any hazard-platform output table.
"""

from __future__ import annotations

from .generators import (  # noqa: F401
    UtilityDomain,
    attach_h3_index,
    exposure_summary,
    generate_conductors,
    generate_equipment,
    generate_poles,
    generate_substations,
    generate_utility_network,
    interactive_network_map,
    join_hazard_to_assets,
)
from .interactive_viz import (  # noqa: F401
    animated_hex_map,
    animated_raster_map,
    conductor_hazard_deck,
    generate_mp4,
    spacetime_cube,
    wind_vector_animation,
)
