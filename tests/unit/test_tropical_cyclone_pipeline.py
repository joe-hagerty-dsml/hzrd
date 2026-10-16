"""Tests for the Tropical Cyclone hazard.

The hazard's distinguishing property is that almost all of its output is
zero - a cyclone touches a given cell on a handful of days a decade - so the
failures worth guarding are the ones that put a small non-zero number
everywhere. One of those shipped during development and is pinned below.
"""

from __future__ import annotations

from typing import ClassVar

import h3
import numpy as np
import pandas as pd
import pytest

from hazard_platform.hazards.tropical_cyclone import kernels
from hazard_platform.hazards.tropical_cyclone.config import (
    TropicalCycloneHazardModelConfig,
)
from hazard_platform.hazards.tropical_cyclone.pipeline import (
    TropicalCycloneHazardPipeline,
)
from hazard_platform.hazards.tropical_cyclone.schemas import (
    HAZARD_DAILY_TROPICAL_CYCLONE,
)
from hazard_platform.sources import hurdat2

KT = hurdat2.KNOTS_TO_MPS


# --------------------------------------------------------------- fixtures
def _cells(points) -> pd.DataFrame:
    cells = [h3.latlng_to_cell(lat, lon, 9) for _, lat, lon in points]
    return pd.DataFrame({
        "h3_index_res9": cells,
        "grid_cell_id": [f"c{i}" for i in range(len(points))],
        "h3_res7": [h3.cell_to_parent(c, 7) for c in cells],
        "h3_res8": [h3.cell_to_parent(c, 8) for c in cells],
        "centroid_lat": [p[1] for p in points],
        "centroid_lon": [p[2] for p in points],
        "elevation_m": 3.0,
        "distance_to_coast_km": 1.0,
        "coast_bearing_deg": 180.0,
    })


def _met(cells: pd.DataFrame, start="2018-10-08", days=5) -> pd.DataFrame:
    dates = pd.date_range(start, periods=days, freq="D")
    return pd.DataFrame([
        {"h3_index_res9": c, "date": d}
        for c in cells["h3_index_res9"] for d in dates
    ])


def _track(
    lat=29.0, lon=-90.0, wind_kt=120.0, when="2018-10-10 12:00", r34=200.0,
) -> pd.DataFrame:
    row = {
        "storm_id": "AL992018", "name": "TESTSTORM",
        "timestamp": pd.Timestamp(when), "record_id": "", "status": "HU",
        "is_tropical": True, "latitude": lat, "longitude": lon,
        "max_wind_mps": wind_kt * KT, "max_wind_kt": wind_kt,
        "min_pressure_mb": 950.0, "radii_measured": True,
        "radius_max_wind_km": float("nan"),
    }
    for threshold, radius_nm in ((34, r34), (50, r34 * 0.6), (64, r34 * 0.45)):
        for quadrant in hurdat2.QUADRANTS:
            row[f"r{threshold}_{quadrant}_km"] = (
                radius_nm * hurdat2.NAUTICAL_MILE_KM
            )
    return pd.DataFrame([row])


# ---------------------------------------------------------------- kernels
@pytest.mark.unit
class TestSaffirSimpsonConformance:
    """The published NHC thresholds. This is the hazard's one external
    standards check, the way ISO 9223 anchors corrosion."""

    @pytest.mark.parametrize(
        ("knots", "category"),
        [(30, 0), (63, 0), (64, 1), (82, 1), (83, 2), (95, 2), (96, 3),
         (112, 3), (113, 4), (136, 4), (137, 5), (180, 5)],
    )
    def test_the_published_boundaries(self, knots, category) -> None:
        got = kernels.saffir_simpson_category(np.array([knots * KT]))
        assert got[0] == category, f"{knots} kt"

    def test_hurricane_force_is_category_one(self) -> None:
        """64 kt is simultaneously the Cat 1 floor and the definition of a
        hurricane; a boundary that drifted would disagree with the name."""
        assert kernels.SAFFIR_SIMPSON_LOWER_KT[0] == 64.0

    def test_nan_wind_is_nan_category_not_zero(self) -> None:
        """0 means "a storm was here and it was not a hurricane"."""
        assert np.isnan(kernels.saffir_simpson_category(np.array([np.nan]))[0])


@pytest.mark.unit
class TestTheIndexIsAnchoredAtZero:
    """A plain logistic returns 0.11 at zero forcing, and this hazard's
    output is almost all zero forcing. Measured during development: on a
    Michael 2018 run, Nashville sat 1,000 km away in a 16 kt breeze and
    scored the same 0.11 as a cell three days after the eyewall had passed.
    Every cell within the influence radius carried that constant."""

    def _index(self, favorability):
        cfg = TropicalCycloneHazardModelConfig().hazard_index
        return kernels.hazard_index(
            np.asarray(favorability, dtype=float),
            scale=cfg.sigmoid_scale, center=cfg.sigmoid_center,
            quiet_day_floor=cfg.quiet_day_floor,
        )

    def test_zero_forcing_gives_exactly_zero(self) -> None:
        assert self._index([0.0])[0] == 0.0

    def test_a_negligible_forcing_stays_negligible(self) -> None:
        """The case a bare epsilon gate misses: a 16 kt wind IS a positive
        forcing, so it clears any gate and lands on the floor."""
        assert self._index([1e-4])[0] < 0.01

    def test_full_forcing_reaches_one(self) -> None:
        assert self._index([1.0])[0] == pytest.approx(1.0, abs=1e-6)

    def test_it_is_monotone(self) -> None:
        out = self._index(np.linspace(0.0, 1.0, 50))
        assert np.all(np.diff(out) >= -1e-12)

    def test_parameters_that_would_flatten_the_index_raise(self) -> None:
        """A logistic saturated across all of [0, 1] is a constant, and a
        constant that then gets min-maxed downstream becomes noise."""
        with pytest.raises(ValueError, match="constant"):
            kernels.hazard_index(
                # A centre far outside [0, 1] saturates the logistic at
                # both ends; a huge SCALE does not, it just sharpens it.
                np.array([0.5]), scale=6.0, center=-50.0,
                quiet_day_floor=0.0,
            )


@pytest.mark.unit
class TestWindAccumulation:
    def test_duration_counts_only_fixes_above_the_threshold(self) -> None:
        wind = np.array([[10.0, 40.0], [20.0, 40.0], [5.0, 5.0]])
        hours = kernels.duration_above_hours(
            wind, threshold_mps=17.49, fix_interval_hours=6.0,
        )
        assert hours.tolist() == [6.0, 12.0]

    def test_energy_is_quadratic_in_wind(self) -> None:
        """Load goes as V^2, so doubling the wind must quadruple the energy."""
        single = kernels.integrated_wind_energy(
            np.array([[10.0]]), fix_interval_hours=6.0,
        )
        double = kernels.integrated_wind_energy(
            np.array([[20.0]]), fix_interval_hours=6.0,
        )
        assert double[0] == pytest.approx(4.0 * single[0])

    def test_a_long_weak_event_can_exceed_a_brief_strong_one(self) -> None:
        """The reason energy is in the composite at all: Sandy battered New
        Jersey for a day at moderate speed, Michael hit Mexico Beach hard and
        briefly, and peak wind alone cannot tell those apart."""
        brief = kernels.integrated_wind_energy(
            np.array([[45.0]]), fix_interval_hours=6.0,
        )
        long = kernels.integrated_wind_energy(
            np.full((8, 1), 25.0), fix_interval_hours=6.0,
        )
        assert long[0] > brief[0]

    def test_damage_rises_faster_than_load(self) -> None:
        cfg = TropicalCycloneHazardModelConfig().wind
        low = kernels.damage_potential(
            np.array([cfg.damage_reference_mps]),
            reference_mps=cfg.damage_reference_mps,
            exponent=cfg.damage_exponent,
        )
        high = kernels.damage_potential(
            np.array([2.0 * cfg.damage_reference_mps]),
            reference_mps=cfg.damage_reference_mps,
            exponent=cfg.damage_exponent,
        )
        assert high[0] / low[0] == pytest.approx(2.0 ** cfg.damage_exponent)
        assert high[0] / low[0] > 4.0, "damage must outrun the V^2 load"


@pytest.mark.unit
class TestSurgeExposure:
    def test_an_onshore_wind_scores_one(self) -> None:
        # Coast lies due south (bearing 180), so an onshore wind blows north.
        assert kernels.onshore_component(
            np.array([0.0]), np.array([180.0]),
        )[0] == pytest.approx(1.0)

    def test_an_offshore_wind_scores_zero(self) -> None:
        """Water leaves rather than piles up; clipped at 0 because the model
        does not represent the drawdown."""
        assert kernels.onshore_component(
            np.array([180.0]), np.array([180.0]),
        )[0] == pytest.approx(0.0)

    def test_an_alongshore_wind_scores_zero(self) -> None:
        assert kernels.onshore_component(
            np.array([90.0]), np.array([180.0]),
        )[0] == pytest.approx(0.0, abs=1e-12)

    def test_both_static_conditions_are_necessary(self) -> None:
        """Multiplicative, not summed: high ground or far inland each removes
        the mechanism on its own."""
        kwargs = {"elevation_scale_m": 6.0, "reach_km": 10.0}
        full = kernels.surge_exposure(
            np.array([1.0]), np.array([0.5]), np.array([1.0]), **kwargs,
        )[0]
        for label, args in (
            ("high ground", (np.array([200.0]), np.array([0.5]), np.array([1.0]))),
            ("far inland", (np.array([1.0]), np.array([300.0]), np.array([1.0]))),
        ):
            assert kernels.surge_exposure(*args, **kwargs)[0] < 0.1 * full, label

    def test_the_onshore_gate_is_off_by_default(self) -> None:
        """Measured on 386 county-days with real 3DEP terrain, gating on an
        onshore wind drops the term's Spearman against property damage from
        +0.3255 to +0.1203 and hard-zeros 36 % of them. Physically it is the
        obvious third condition; empirically it destroys the term, so it is
        off and the evidence is in the kernel docstring."""
        kwargs = {"elevation_scale_m": 6.0, "reach_km": 10.0}
        offshore = kernels.surge_exposure(
            np.array([1.0]), np.array([0.5]), np.array([0.0]), **kwargs,
        )[0]
        assert offshore > 0.0, "an offshore wind must not zero the exposure"

    def test_the_gate_still_works_when_switched_on(self) -> None:
        """Off by default is not the same as removed - the term is kept so
        the open question stays testable rather than deleted."""
        kwargs = {"elevation_scale_m": 6.0, "reach_km": 10.0,
                  "use_onshore_gate": True}
        onshore = kernels.surge_exposure(
            np.array([1.0]), np.array([0.5]), np.array([1.0]), **kwargs,
        )[0]
        offshore = kernels.surge_exposure(
            np.array([1.0]), np.array([0.5]), np.array([0.0]), **kwargs,
        )[0]
        assert offshore == 0.0
        assert onshore > 0.0

    def test_a_missing_elevation_reduces_exposure(self) -> None:
        """An unmeasured cell must not invent a hazard."""
        kwargs = {"elevation_scale_m": 6.0, "reach_km": 10.0}
        known = kernels.surge_exposure(
            np.array([1.0]), np.array([0.5]), np.array([1.0]), **kwargs,
        )[0]
        unknown = kernels.surge_exposure(
            np.array([np.nan]), np.array([0.5]), np.array([1.0]), **kwargs,
        )[0]
        assert unknown < known


@pytest.mark.unit
class TestTheFlatFieldGuard:
    def test_an_all_zero_field_normalises_to_a_half_not_to_noise(self) -> None:
        """On most days every input is exactly zero, so the min-max range IS
        degenerate - dividing by it amplifies round-off into a full-range
        field that looks like signal."""
        out = kernels.min_max_normalize(np.zeros(100))
        assert np.all(out == 0.5)

    def test_a_real_field_still_spans_the_unit_interval(self) -> None:
        out = kernels.min_max_normalize(np.array([2.0, 4.0, 6.0]))
        assert out.tolist() == [0.0, 0.5, 1.0]


# --------------------------------------------------------------- pipeline
@pytest.mark.unit
class TestThePipeline:
    POINTS: ClassVar[list] = [
        ("landfall", 29.0, -90.0), ("near", 30.0, -90.0),
        ("far", 40.0, -75.0),
    ]

    def test_output_matches_the_registered_schema_exactly(self) -> None:
        cells = _cells(self.POINTS)
        gold = TropicalCycloneHazardPipeline().run(
            _met(cells), cells, _track(),
        )
        expected = [f.name for f in HAZARD_DAILY_TROPICAL_CYCLONE.fields]
        assert list(gold.columns) == expected

    def test_one_row_per_cell_per_day(self) -> None:
        cells = _cells(self.POINTS)
        gold = TropicalCycloneHazardPipeline().run(
            _met(cells, days=5), cells, _track(),
        )
        assert len(gold) == len(self.POINTS) * 5

    def test_a_cell_no_storm_touched_scores_exactly_zero(self) -> None:
        cells = _cells(self.POINTS)
        gold = TropicalCycloneHazardPipeline().run(
            _met(cells), cells, _track(),
        )
        untouched = gold[gold["peak_wind_mps"] == 0.0]
        assert len(untouched) > 0
        assert (untouched["tropical_cyclone_hazard_index"] == 0.0).all()

    def test_the_index_falls_off_with_distance(self) -> None:
        cells = _cells(self.POINTS)
        gold = TropicalCycloneHazardPipeline().run(
            _met(cells), cells, _track(),
        )
        peak = gold.groupby("centroid_lat")[
            "tropical_cyclone_hazard_index"
        ].max()
        assert peak.loc[29.0] > peak.loc[30.0] >= peak.loc[40.0]

    def test_no_tracks_reports_zero_and_flags_it(self) -> None:
        """Absence of data must not read as a quiet season."""
        cells = _cells(self.POINTS)
        gold = TropicalCycloneHazardPipeline().run(_met(cells), cells, None)
        assert (gold["tropical_cyclone_hazard_index"] == 0.0).all()
        assert not gold["coverage_flag"].any()
        assert (gold["confidence_score"] == 0.0).all()

    def test_a_covered_run_is_flagged_covered(self) -> None:
        cells = _cells(self.POINTS)
        gold = TropicalCycloneHazardPipeline().run(
            _met(cells), cells, _track(),
        )
        assert gold["coverage_flag"].all()

    def test_pre_2004_fixes_are_skipped_not_scored_as_calm(self) -> None:
        """Those seasons carry no quadrant radii, so a wind field cannot be
        built and scoring them zero would read as fair weather."""
        cells = _cells(self.POINTS)
        old = _track(when="1995-08-20 12:00")
        old["radii_measured"] = False
        for threshold in hurdat2.RADII_THRESHOLDS_KT:
            for quadrant in hurdat2.QUADRANTS:
                old[f"r{threshold}_{quadrant}_km"] = float("nan")
        gold = TropicalCycloneHazardPipeline().run(
            _met(cells, start="1995-08-18"), cells, old,
        )
        assert (gold["peak_wind_mps"] == 0.0).all()

    def test_the_storm_is_named_on_the_days_it_touched(self) -> None:
        """A non-zero index has to be traceable to a system."""
        cells = _cells(self.POINTS)
        gold = TropicalCycloneHazardPipeline().run(
            _met(cells), cells, _track(),
        )
        hit = gold[gold["peak_wind_mps"] > 0]
        assert (hit["storm_name"] == "TESTSTORM").all()
        assert gold[gold["peak_wind_mps"] == 0]["storm_name"].isna().all()

    def test_surge_is_gated_on_a_storm_being_present(self) -> None:
        """Otherwise every low coastal cell carries a permanent surge score
        on calm days, which is a susceptibility masquerading as a hazard."""
        cells = _cells(self.POINTS)
        gold = TropicalCycloneHazardPipeline().run(
            _met(cells), cells, _track(),
        )
        quiet = gold[gold["peak_wind_mps"] == 0.0]
        assert (quiet["surge_exposure"] == 0.0).all()

    def test_an_empty_met_frame_raises_rather_than_returning_nothing(
        self,
    ) -> None:
        cells = _cells(self.POINTS)
        with pytest.raises(ValueError, match="empty"):
            TropicalCycloneHazardPipeline().run(
                pd.DataFrame(columns=["h3_index_res9", "date"]), cells,
                _track(),
            )

    def test_missing_support_columns_fall_back_without_failing(self) -> None:
        """Terrain and coastline readers are optional everywhere else here."""
        cells = _cells(self.POINTS).drop(
            columns=["elevation_m", "distance_to_coast_km",
                     "coast_bearing_deg"],
        )
        gold = TropicalCycloneHazardPipeline().run(
            _met(cells), cells, _track(),
        )
        assert gold["tropical_cyclone_hazard_index"].notna().all()

    def test_the_index_stays_in_the_unit_interval(self) -> None:
        cells = _cells(self.POINTS)
        gold = TropicalCycloneHazardPipeline().run(
            _met(cells), cells, _track(wind_kt=165.0),
        )
        index = gold["tropical_cyclone_hazard_index"]
        assert index.min() >= 0.0
        assert index.max() <= 1.0
