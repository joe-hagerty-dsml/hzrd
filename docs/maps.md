# Maps

`hzrd` draws hazard fields two ways. The GPU path is the default for anything
at scale; the Leaflet path is kept for small maps and for environments without
WebGL.

## The GPU path

```python
from hazard_platform.viz.plat_maps import hex_map

hex_map(
    df, "hazard_index",
    date="2026-02-01",
    title="Soil saturation",
    unit="ratio",
    mode="dark",
    domain=(0.0, 1.0),            # fix the scale so months are comparable
    save_path="out/soil.html",
)
```

Requires the extra: `pip install "hazard-platform[maps]"`.

Output is one self-contained HTML file — no server, no build step, no API key.
Cell identifiers go to the GPU unresolved, so the payload carries no
coordinates at all.

### Why the default changed

Leaflet materializes one SVG polygon per cell. Measured on identical data:

| cells | Leaflet | GPU |
|---|---|---|
| 500 | 0.49 MB, 500 DOM nodes | 0.02 MB, none |
| 10,000 | 9.56 MB, 10,000 DOM nodes | 0.29 MB, none |
| 50,000 | cannot generate within a minute | 1.44 MB, 0.23 s |

A single state at resolution 9 is hundreds of thousands of cells. The DOM
column is what governs whether panning is smooth, because the browser
re-lays-out every node it holds.

### Fixing the color domain

Without `domain=`, the scale fits each frame, so a quiet month renders as
severely as a storm. Pass the same domain whenever two maps will be compared —
this is the single most common way a hazard map misleads.

## Network maps

```python
from hazard_platform.viz.plat_maps import network_map

network_map(poles, conductors, substations, equipment,
            hazard_col="hazard_index", mode="dark",
            save_path="out/network.html")
```

Conductors are accepted as endpoint columns
(`from_lat`/`from_lon`/`to_lat`/`to_lon`), a `geometry` column of coordinate
pairs, or a single ordered run of vertices. Each asset class takes its own
categorical hue, except when `hazard_col` is supplied, in which case the poles
are shaded by hazard instead — a marker cannot carry two encodings without one
of them lying.

## The Leaflet path

`SpatialMapper.folium_hex_map` and `interactive_network_map` still work and
still return `folium.Map` objects. Both now emit a `DeprecationWarning` naming
the GPU replacement, and neither is scheduled for removal: a few hundred cells
in a notebook renders fine and needs no extra dependency.

### Two things to know if you keep using it

**CartoDB raster tiles now require an API key.** folium 1.0 warns on
`tiles="CartoDB positron"`. Both functions here previously defaulted to it and
now default to OpenStreetMap, which needs no key. If you have your own folium
code, searching for `CartoDB` will find the same issue.

**There is no key-free dark basemap.** Dark mode on the Leaflet path styles
panels and legends only. The GPU path uses CARTO's vector GL styles, which are
open and do have a designed dark map.

Further limitations — CPU-side boundary computation, the feature ceiling, no
extrusion — are documented in
[plat's renderer notes](https://github.com/joe-hagerty-dsml/plat/blob/main/docs/renderers.md).
