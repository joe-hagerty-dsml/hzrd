"""Tests for foundation.spatial.neighbors."""

from __future__ import annotations

import h3
import pytest

from hazard_platform.foundation.spatial.neighbors import (
    downslope_neighbors,
    downslope_weights,
    upwind_neighbors,
)


@pytest.mark.unit
def test_upwind_neighbors_picks_north_when_wind_from_north() -> None:
    center = h3.latlng_to_cell(41.0, -71.0, 9)
    ranked = upwind_neighbors(center, prevailing_direction_deg=0.0, k=1)
    nb, score = ranked[0]
    nb_lat, _ = h3.cell_to_latlng(nb)
    src_lat, _ = h3.cell_to_latlng(center)
    assert nb_lat > src_lat  # picked a northward neighbor
    assert 0.0 <= score <= 1.0


@pytest.mark.unit
def test_upwind_neighbors_picks_south_when_wind_from_south() -> None:
    center = h3.latlng_to_cell(41.0, -71.0, 9)
    ranked = upwind_neighbors(center, prevailing_direction_deg=180.0, k=1)
    nb, _ = ranked[0]
    nb_lat, _ = h3.cell_to_latlng(nb)
    src_lat, _ = h3.cell_to_latlng(center)
    assert nb_lat < src_lat


@pytest.mark.unit
def test_upwind_returns_up_to_k_results() -> None:
    center = h3.latlng_to_cell(41.0, -71.0, 9)
    ranked = upwind_neighbors(center, prevailing_direction_deg=0.0, k=3)
    assert len(ranked) == 3


@pytest.mark.unit
def test_downslope_neighbors_picks_lowest_first() -> None:
    center = h3.latlng_to_cell(41.0, -71.0, 9)
    neighbors = [c for c in h3.grid_ring(center, 1)]
    dem = {center: 100.0}
    for i, nb in enumerate(neighbors):
        dem[nb] = 100.0 - 5.0 * (i + 1)  # increasing drop
    ranked = downslope_neighbors(center, dem_lookup=dem, k=3)
    assert len(ranked) == 3
    drops = [d for _, d in ranked]
    assert drops == sorted(drops, reverse=True)
    assert drops[0] == max(100.0 - dem[nb] for nb in neighbors)


@pytest.mark.unit
def test_downslope_neighbors_excludes_uphill() -> None:
    center = h3.latlng_to_cell(41.0, -71.0, 9)
    neighbors = list(h3.grid_ring(center, 1))
    dem = {center: 100.0}
    for nb in neighbors:
        dem[nb] = 150.0  # all uphill
    ranked = downslope_neighbors(center, dem_lookup=dem, k=6)
    assert ranked == []


@pytest.mark.unit
def test_downslope_weights_sum_to_one() -> None:
    center = h3.latlng_to_cell(41.0, -71.0, 9)
    neighbors = list(h3.grid_ring(center, 1))
    dem = {center: 100.0}
    for i, nb in enumerate(neighbors):
        dem[nb] = 100.0 - 5.0 * (i + 1)
    weights = downslope_weights(center, dem_lookup=dem)
    assert pytest.approx(sum(weights.values()), abs=1e-9) == 1.0


@pytest.mark.unit
def test_downslope_weights_empty_in_pit() -> None:
    center = h3.latlng_to_cell(41.0, -71.0, 9)
    neighbors = list(h3.grid_ring(center, 1))
    dem = {center: 50.0}
    for nb in neighbors:
        dem[nb] = 100.0
    assert downslope_weights(center, dem_lookup=dem) == {}


@pytest.mark.unit
def test_downslope_raises_when_source_missing_from_dem() -> None:
    center = h3.latlng_to_cell(41.0, -71.0, 9)
    with pytest.raises(KeyError, match="dem_lookup missing source cell"):
        downslope_neighbors(center, dem_lookup={})
