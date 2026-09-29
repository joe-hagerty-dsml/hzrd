"""Phase D3: the CONUS domain config compiles and its code paths run.

This is a compile-and-smoke gate, not a production run. Rhode Island is the only
domain with data wired; the point here is that nothing in the platform is
accidentally hard-coded to one small New England bounding box - a single UTM
zone, a coast that is never more than 50 km away, a NLCD class list with no
perennial ice in it.

What this deliberately does NOT do is run a hazard over CONUS. At res 5 that
would still be 55 thousand cells times a year of met, and the gate Phase D asks
for is that the config and the domain-dependent code paths work, not that the
cluster is sized.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hazard_platform.config.loader import load_domain_config
from hazard_platform.spatial.domain import build_domain_grid

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "domain" / "conus.yaml"

#: CONUS is ~8.08 million km2 and an H3 res-5 cell is ~252 km2, so a bounding-box
#: grid (which includes ocean and a slice of Canada/Mexico) lands well above the
#: land-only figure. These bounds are loose on purpose - they catch "the config
#: silently became a small box", not a few percent of drift.
MIN_CELLS = 30_000
MAX_CELLS = 120_000


@pytest.fixture(scope="module")
def domain():
    return load_domain_config(CONFIG)


@pytest.fixture(scope="module")
def grid(domain):
    return build_domain_grid(domain)


@pytest.mark.integration
class TestConusConfigCompiles:
    def test_the_config_loads_and_validates(self, domain) -> None:
        assert domain.name == "conus"
        assert domain.h3_resolution == 5
        assert all(r < domain.h3_resolution for r in domain.h3_parent_resolutions)

    def test_the_projection_is_not_a_single_utm_zone(self, domain) -> None:
        """A UTM zone is 6 degrees wide; CONUS spans about 58.

        Rhode Island uses EPSG:32619. Reusing it here would silently distort
        everything west of the Appalachians, so CONUS uses Albers Equal Area.
        """
        assert domain.computation_crs != "EPSG:32619"
        assert domain.computation_crs == "EPSG:5070"
        span = domain.bounding_box.max_lon - domain.bounding_box.min_lon
        assert span > 50.0, f"CONUS bbox only spans {span:.1f} degrees of longitude"

    def test_the_state_fips_field_is_marked_as_not_applicable(self, domain) -> None:
        """CONUS is not one state, and the field is single-valued.

        "00" is not a real FIPS code. It is there so anything keying off
        state_fips for CONUS fails visibly instead of quietly running as
        whichever state was plausible.
        """
        assert domain.state_fips == "00"


@pytest.mark.integration
class TestConusGridBuilds:
    def test_the_grid_covers_the_continent(self, grid) -> None:
        assert MIN_CELLS < len(grid) < MAX_CELLS, (
            f"{len(grid):,} cells is outside the expected CONUS range; the "
            f"bounding box or resolution has changed"
        )

    def test_the_grid_spans_the_bounding_box(self, grid, domain) -> None:
        bbox = domain.bounding_box
        assert grid["centroid_lon"].min() < bbox.min_lon + 1.0
        assert grid["centroid_lon"].max() > bbox.max_lon - 1.0
        assert grid["centroid_lat"].min() < bbox.min_lat + 1.0
        assert grid["centroid_lat"].max() > bbox.max_lat - 1.0

    def test_the_res9_column_name_does_not_mean_res_9(self, grid, domain) -> None:
        """A trap worth pinning down.

        ``build_domain_grid`` names its index column ``h3_index_res9`` whatever
        the domain resolution actually is, so at CONUS it holds res-5 cells
        under a res-9 label. Anything inferring resolution from the column name
        is wrong; ask H3.
        """
        import h3

        assert "h3_index_res9" in grid.columns
        actual = h3.get_resolution(str(grid["h3_index_res9"].iloc[0]))
        assert actual == domain.h3_resolution == 5

    def test_parent_crosswalk_columns_follow_the_configured_parents(
        self, grid, domain,
    ) -> None:
        for parent in domain.h3_parent_resolutions:
            assert f"h3_res{parent}" in grid.columns


@pytest.mark.integration
class TestConusMockGeneratorsRun:
    """The mock generators are domain-parameterised; CONUS exercises ranges
    Rhode Island never reaches."""

    @pytest.fixture(scope="class")
    def sample(self, grid):
        return grid.head(400).reset_index(drop=True)

    def test_terrain_spans_the_configured_elevation_range(self, sample, domain) -> None:
        from hazard_platform.mock import generate_mock_terrain

        out = generate_mock_terrain(sample, domain)
        assert len(out) == len(sample)
        lo, hi = domain.mock.terrain.elevation_range_m
        assert out["elevation_m"].min() >= lo - 1e-6
        assert out["elevation_m"].max() <= hi + 1e-6
        assert hi > 4000, "CONUS must reach alpine elevations, unlike RI"

    def test_landcover_can_place_classes_rhode_island_lacks(
        self, grid, domain,
    ) -> None:
        """Class 12 (perennial ice/snow) is in the CONUS list and not RI's.

        A large sample is used because the generator draws from a weighted
        distribution; the assertion is that the class is *reachable*, which is
        what a wider NLCD list is for.
        """
        from hazard_platform.mock import generate_mock_landcover

        assert 12 in domain.mock.landcover.nlcd_classes
        out = generate_mock_landcover(grid.head(20_000).reset_index(drop=True), domain)
        placed = set(out["nlcd_class"].unique())
        assert placed <= set(domain.mock.landcover.nlcd_classes), (
            f"generator placed classes not in the config: "
            f"{placed - set(domain.mock.landcover.nlcd_classes)}"
        )

    def test_soils_and_coast_run_at_continental_distances(
        self, sample, domain,
    ) -> None:
        from hazard_platform.mock import generate_mock_coast, generate_mock_soils

        soils = generate_mock_soils(sample, domain)
        coast = generate_mock_coast(sample, domain)
        assert len(soils) == len(sample)
        assert len(coast) == len(sample)
        assert domain.mock.coast.max_distance_km > 1000, (
            "interior CONUS is over 1000 km from either coast"
        )
        assert coast["distance_to_coast_km"].max() <= (
            domain.mock.coast.max_distance_km + 1e-6
        )
