"""Tests for the 2D terrain parameter maps.

These exist because of a gap the dashboard shipped with: ``terrain_3d`` drapes
a hazard over the DEM and in doing so shows exactly **one** terrain parameter -
the elevation it uses as the surface height. The other twenty-eight that
``sources.dem`` measures appeared nowhere. An audit of a rendered flood page
found ``elevation_m`` in section 9 and no slope, HAND, TWI, TPI, curvature or
roughness map at all.

That matters because those are the parameters the terrain work is about:
measured per H3 res-9 cell, hillslope position, direction, routed flow and
total curvature each carry over 99 % of their variance independently of
elevation and slope.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("plotly")

from hazard_platform.viz import offline as O
from hazard_platform.viz import terrain_maps as TM


def _frame(n: int = 80, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {
        "centroid_lat": 41.2 + rng.random(n) * 0.8,
        "centroid_lon": -71.9 + rng.random(n) * 0.8,
    }
    for parameter in TM.TERRAIN_PARAMETERS:
        if parameter.diverging:
            data[parameter.column] = rng.normal(0.0, 2.0, n)
        else:
            data[parameter.column] = rng.uniform(0.0, 100.0, n)
    return pd.DataFrame(data)


@pytest.mark.unit
class TestTheParameterSelector:
    def test_one_trace_and_one_button_per_parameter(self) -> None:
        figure = TM.terrain_parameter_map(_frame())
        assert len(figure.data) == len(TM.TERRAIN_PARAMETERS)
        assert len(figure.layout.updatemenus[0].buttons) == len(figure.data)

    def test_exactly_one_trace_starts_visible(self) -> None:
        figure = TM.terrain_parameter_map(_frame())
        assert sum(bool(t.visible) for t in figure.data) == 1
        assert figure.data[0].visible is True

    def test_each_button_shows_exactly_its_own_trace(self) -> None:
        """A button that left two visible would stack two colour scales on one
        map, which is unreadable rather than merely wrong."""
        figure = TM.terrain_parameter_map(_frame())
        for index, button in enumerate(figure.layout.updatemenus[0].buttons):
            visible = button.args[0]["visible"]
            assert sum(visible) == 1
            assert visible[index] is True

    def test_the_title_changes_with_the_selection(self) -> None:
        """Otherwise the reader is looking at a HAND map captioned elevation."""
        figure = TM.terrain_parameter_map(_frame())
        titles = {
            b.args[1]["title"]["text"]
            for b in figure.layout.updatemenus[0].buttons
        }
        assert len(titles) == len(figure.data)

    def test_every_button_title_carries_units_and_a_meaning(self) -> None:
        figure = TM.terrain_parameter_map(_frame())
        for button, parameter in zip(
            figure.layout.updatemenus[0].buttons, TM.TERRAIN_PARAMETERS,
            strict=True,
        ):
            text = button.args[1]["title"]["text"]
            assert parameter.units in text
            assert parameter.meaning[:20] in text


@pytest.mark.unit
class TestSignedParametersAreCentredOnZero:
    """Zero is a real boundary for each of these - convex against concave,
    ridge against valley, north-facing against south, exposed against
    sheltered. Centring on the data's midpoint would move that boundary to
    wherever the sample happens to sit."""

    def test_a_diverging_parameter_breaks_at_zero(self) -> None:
        figure = TM.terrain_parameter_map(_frame())
        for trace, parameter in zip(
            figure.data, TM.TERRAIN_PARAMETERS, strict=True,
        ):
            if parameter.diverging:
                assert trace.marker.cmid == 0, parameter.column
                assert trace.marker.cmin == -trace.marker.cmax

    def test_a_magnitude_parameter_is_not_forced_symmetric(self) -> None:
        figure = TM.terrain_parameter_map(_frame())
        for trace, parameter in zip(
            figure.data, TM.TERRAIN_PARAMETERS, strict=True,
        ):
            if not parameter.diverging:
                assert trace.marker.cmid is None, parameter.column

    def test_one_outlier_does_not_flatten_the_scale(self) -> None:
        """Curvature and TPI are long-tailed. Using the maximum would put
        every ordinary cell in the middle colour."""
        values = np.concatenate([np.random.default_rng(1).normal(0, 1, 500),
                                 [500.0]])
        low, high = TM._symmetric_range(values)
        assert high < 50.0, "the outlier set the range"
        assert low == -high

    def test_an_all_nan_column_gives_a_usable_range(self) -> None:
        low, high = TM._symmetric_range(np.full(10, np.nan))
        assert np.isfinite(low) and np.isfinite(high)
        assert low < high


@pytest.mark.unit
class TestAvailabilityAndHonesty:
    def test_a_missing_parameter_is_skipped_not_drawn_empty(self) -> None:
        frame = _frame().drop(columns=["hand_m", "twi"])
        figure = TM.terrain_parameter_map(frame)
        names = {t.name for t in figure.data}
        assert "Height above nearest drainage" not in names
        assert len(figure.data) == len(TM.TERRAIN_PARAMETERS) - 2

    def test_an_all_nan_parameter_is_skipped(self) -> None:
        frame = _frame()
        frame["vrm"] = np.nan
        figure = TM.terrain_parameter_map(frame)
        assert "Vector ruggedness" not in {t.name for t in figure.data}

    def test_no_parameters_at_all_returns_none(self) -> None:
        frame = _frame()[["centroid_lat", "centroid_lon"]]
        assert TM.terrain_parameter_map(frame) is None

    def test_a_missing_coordinate_is_named(self) -> None:
        with pytest.raises(KeyError, match="centroid_lat"):
            TM.terrain_parameter_map(
                _frame().drop(columns=["centroid_lat"]),
            )

    def test_tri_is_not_offered(self) -> None:
        """It correlates 0.993 with mean slope and 1.4 % of its variance is
        independent of elevation and slope, so a TRI map is a slope map with a
        different title - and offering it would imply otherwise."""
        assert "tri_m" not in {p.column for p in TM.TERRAIN_PARAMETERS}

    def test_the_heat_load_entry_discloses_that_it_is_mostly_latitude(self) -> None:
        """Aggregated to a county it is 97.9 % latitude, because averaging
        folds the slope and aspect out of McCune & Keon's index."""
        entry = next(
            p for p in TM.TERRAIN_PARAMETERS if p.column == "heat_load_index"
        )
        assert "latitude" in entry.meaning

    def test_the_shelter_entry_states_the_sign_convention(self) -> None:
        entry = next(
            p for p in TM.TERRAIN_PARAMETERS if p.column == "shelter_sx_deg"
        )
        assert "NEGATIVE" in entry.meaning

    def test_every_parameter_carries_units_and_a_meaning(self) -> None:
        for parameter in TM.TERRAIN_PARAMETERS:
            assert parameter.units.strip(), parameter.column
            assert len(parameter.meaning) > 20, parameter.column

    def test_the_map_needs_no_tiles(self) -> None:
        figure = TM.terrain_parameter_map(_frame())
        assert figure.layout.mapbox.style == O.OFFLINE_BASEMAP
        O.assert_self_contained(
            figure.to_html(full_html=True, include_plotlyjs=False),
        )
