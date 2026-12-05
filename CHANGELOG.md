# Changelog

All notable changes to `hzrd` are recorded here, following
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Full documentation set: getting started, user guide, physical reference
  with citations and generated figures, map guide, acceptance tests and
  development lifecycle.
- `hazard_platform.viz.plat_maps` - hex, asset-overlay and network maps
  rendered on the GPU through [`plat`](https://github.com/joe-hagerty-dsml/plat),
  with the H3 identifiers resolved on the card rather than expanded to
  polygons in Python.
- Six generated figures covering the heat balance, galloping stability,
  aeolian frequency, frost depth, salt spray and precipitation phase
  partition. Reproducible byte-for-byte, and gated as such in CI.
- `01_hazard_kernels.ipynb`, exercising the kernels the figures are drawn
  from.
- Continuous integration with a lint configuration matched to the codebase,
  recording remaining rule debt explicitly with counts.

### Changed
- `SpatialMapper.folium_hex_map` and `interactive_network_map` now emit a
  `DeprecationWarning` naming the GPU replacement. Neither is scheduled for
  removal: a few hundred cells in a notebook renders fine and needs no extra
  dependency.
- Both default to OpenStreetMap tiles instead of CartoDB, which began
  requiring an API key in folium 1.0 - the previous default would have left
  data drawn over a blank background at CARTO's discretion.

### Fixed
- Tile slices bound as default arguments in the terrain extractor, so the
  closure cannot capture a loop variable if it is ever deferred.
- The README reported 1,681 tests in one place and 1,555 in another; the
  suite actually holds 3,196 test functions across 224 files.

## [0.1.0]

### Added
- Physics-first hazard kernels: wind, ice, wet snow, drought, soil saturation,
  corrosion, thermal stress, snow shedding and line slap.
- Terrain, hydrography and climatology source pipelines.
- Spatio-temporal gold layer keyed by cell and day.

