"""Panel-execution contracts shared by every panelized hazard pipeline.

These pipelines process cells as ``(n_cells, n_days)`` panels rather than
one cell at a time. Panels are a batching strategy only, so three things
must hold for every hazard, and they are asserted here once rather than
restated per hazard:

1. ``execution.max_cells_per_panel`` never changes a result.
2. Ragged date coverage, which forces cells into separate panels, never
   changes a result.
3. A cell's physics never depends on its panel neighbours - running it
   alone reproduces it exactly.

The documented exception is a hazard index that is min-max normalized
across the whole result frame, which makes it a function of the cell set.
Each hazard declares such columns below, and
``test_only_declared_columns_depend_on_the_cell_set`` fails if the real set
ever drifts from the declaration.

WIND DECLARES NONE, as of 2026-10-22: it normalises against a fixed
reference - the dynamic pressure at a design-level gust - so a cell's index
is identical whether run alone or beside a thousand others. That is the
property a hazard map needs and min-max cannot give, and an empty
declaration is how this module asserts it. The remaining hazards are
expected to follow.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pytest

from hazard_platform.hazards.corrosion.pipeline import CorrosionHazardPipeline
from hazard_platform.hazards.drought.pipeline import DroughtHazardPipeline
from hazard_platform.hazards.frost_heave.pipeline import FrostHeaveHazardPipeline
from hazard_platform.hazards.galloping.pipeline import GallopingHazardPipeline
from hazard_platform.hazards.ice.pipeline import IceHazardPipeline
from hazard_platform.hazards.salt_spray.pipeline import SaltSprayHazardPipeline
from hazard_platform.hazards.snow.pipeline import SnowHazardPipeline
from hazard_platform.hazards.soil.pipeline import SoilHazardPipeline
from hazard_platform.hazards.thermal.pipeline import ThermalHazardPipeline
from hazard_platform.hazards.thermal_sag.pipeline import (
    ThermalSagHazardPipeline,
)
from hazard_platform.hazards.wet_dry.pipeline import WetDryHazardPipeline
from hazard_platform.hazards.wind.pipeline import WindHazardPipeline
from hazard_platform.hazards.wind_fatigue.pipeline import (
    WindFatigueHazardPipeline,
)

# Set per run, expected to differ between any two runs.
RUN_METADATA_COLUMNS = (
    "run_id",
    "processing_timestamp",
    "forecast_issue_time",
    "forecast_valid_time",
    "forecast_horizon_hours",
)

KEY = ["h3_index_res9", "date"]


def _cell(i: int) -> str:
    return f"8928308{i:04d}ffff"


def _met(n_cells: int, n_days: int, *, ragged: bool = False) -> pd.DataFrame:
    """Seeded daily forcing carrying the column superset these hazards read.

    The seasonal cycle crosses 0 C so the freezing, phase-partition and
    melt branches all see signal, and precipitation is intermittent so
    wet and dry spells both occur.
    """
    rng = np.random.default_rng(4242)
    all_dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    parts = []
    for i in range(n_cells):
        dates = all_dates[: n_days - 17 * (i % 3)] if ragged else all_dates
        k = len(dates)
        t_mean = 2.0 - 9.0 * np.cos(2 * np.pi * np.arange(k) / 365.25)
        t_mean += rng.normal(0.0, 3.0, k)
        diurnal = rng.uniform(4.0, 9.0, k)
        parts.append(pd.DataFrame({
            "h3_index_res9": _cell(i),
            "date": dates,
            "timestamp": dates,
            "temperature_min_c": t_mean - diurnal / 2,
            "temperature_max_c": t_mean + diurnal / 2,
            "temperature_mean_c": t_mean,
            "precipitation_mm": rng.gamma(0.5, 8.0, k) * (rng.random(k) < 0.4),
            "relative_humidity_mean_pct": np.clip(
                rng.normal(78.0, 10.0, k), 20.0, 100.0,
            ),
            "relative_humidity_max_pct": np.clip(
                rng.normal(95.0, 4.0, k), 40.0, 100.0,
            ),
            "wind_speed_mps": np.maximum(rng.normal(6.0, 2.5, k), 0.5),
            "wind_direction_deg": rng.uniform(0.0, 360.0, k),
            "radiation_wm2": np.maximum(rng.normal(120.0, 50.0, k), 20.0),
            "vpd_kpa": np.maximum(rng.normal(0.5, 0.3, k), 0.0),
        }))
    return pd.concat(parts, ignore_index=True)


def _grid(n_cells: int) -> pd.DataFrame:
    return pd.DataFrame([{
        "h3_index_res9": _cell(i),
        "grid_cell_id": f"cell-{i}",
        "h3_res7": "res7",
        "h3_res8": "res8",
        "centroid_lat": 41.5 + 0.01 * i,
        "centroid_lon": -71.5 + 0.01 * i,
    } for i in range(n_cells)])


def _drought_support(n_cells: int) -> pd.DataFrame:
    """Grid plus the soil/radiation support drought reads."""
    support = _grid(n_cells)
    support["clay_fraction"] = np.linspace(0.08, 0.45, n_cells)
    support["ra_mj_m2_day"] = 25.0
    return support


def _soil_support(n_cells: int) -> pd.DataFrame:
    """Grid plus the soil-hydraulics support the soil hazard reads."""
    support = _grid(n_cells)
    support["runoff_coefficient"] = np.linspace(0.2, 0.6, n_cells)
    support["infiltration_capacity_mm_hr"] = np.linspace(4.0, 16.0, n_cells)
    support["drainage_factor"] = 0.5
    support["storage_capacity_mm"] = np.linspace(80.0, 180.0, n_cells)
    support["surface_wetness_index"] = 0.4
    support["lateral_redistribution_factor"] = np.linspace(0.05, 0.4, n_cells)
    return support


def _frost_heave_support(n_cells: int) -> pd.DataFrame:
    """Grid plus the soil/terrain support frost heave reads."""
    support = _grid(n_cells)
    support["silt_fraction"] = np.linspace(0.05, 0.75, n_cells)
    support["clay_fraction"] = np.linspace(0.05, 0.40, n_cells)
    support["awc_mm"] = np.linspace(80.0, 220.0, n_cells)
    support["slope_deg"] = np.linspace(0.5, 18.0, n_cells)
    support["flow_accumulation"] = np.linspace(200.0, 5.0, n_cells)
    support["z0_m"] = 0.1
    support["land_cover_modifier"] = 0.0
    support["drainage_limitation"] = np.linspace(0.8, 0.1, n_cells)
    support["ra_mj_m2_day"] = 20.0
    return support


def _wet_dry_support(n_cells: int) -> pd.DataFrame:
    """Grid plus the soil/canopy support wet-dry cycling reads."""
    support = _grid(n_cells)
    support["clay_fraction"] = np.linspace(0.05, 0.60, n_cells)
    support["awc_mm"] = np.linspace(90.0, 210.0, n_cells)
    support["canopy_fraction"] = np.linspace(0.0, 0.8, n_cells)
    support["ra_mj_m2_day"] = 22.0
    return support


def _salt_spray_support(n_cells: int) -> pd.DataFrame:
    """Grid plus the coastal geometry salt spray reads."""
    support = _grid(n_cells)
    support["distance_to_coast_km"] = np.linspace(0.2, 30.0, n_cells)
    support["coast_bearing_deg"] = 200.0
    support["fetch_km"] = 80.0
    support["open_water_fraction"] = 0.7
    support["wind_exposure"] = np.linspace(0.8, 0.3, n_cells)
    support["canopy_fraction"] = 0.2
    return support


def _wind_fatigue_support(n_cells: int) -> pd.DataFrame:
    """Grid plus the roughness / conductor support wind fatigue reads."""
    support = _grid(n_cells)
    support["z0_m"] = np.geomspace(0.0002, 1.5, n_cells)
    support["conductor_diameter_m"] = 0.028
    support["damping_index"] = np.linspace(0.05, 0.6, n_cells)
    return support


def _thermal_sag_support(n_cells: int) -> pd.DataFrame:
    """Grid plus the span geometry thermal sag reads.

    Height rises with span so every cell is a buildable configuration - a
    long span on a low structure would read as violating before any heating.
    """
    support = _grid(n_cells)
    support["span_m"] = np.linspace(120.0, 400.0, n_cells)
    support["attachment_height_m"] = 11.0 + 0.030 * support["span_m"]
    support["design_clearance_m"] = 7.0
    support["conductor_diameter_m"] = 0.028
    support["line_bearing_deg"] = 90.0
    support["current_a"] = 600.0
    return support


def _galloping_support(n_cells: int) -> pd.DataFrame:
    """Grid plus the span / spacing / orientation support galloping reads."""
    support = _grid(n_cells)
    support["span_m"] = np.linspace(150.0, 420.0, n_cells)
    support["sag_fraction"] = np.linspace(0.018, 0.042, n_cells)
    support["phase_spacing_m"] = np.linspace(6.5, 2.8, n_cells)
    support["line_bearing_deg"] = np.linspace(0.0, 170.0, n_cells)
    support["wind_exposure"] = np.linspace(0.85, 0.25, n_cells)
    return support


def _corrosion_support(n_cells: int) -> pd.DataFrame:
    support = _grid(n_cells)
    support["marine_exposure_index"] = np.linspace(0.05, 0.95, n_cells)
    return support


def _wind_support(n_cells: int) -> pd.DataFrame:
    support = _grid(n_cells)
    support["z0_m"] = np.linspace(0.05, 1.2, n_cells)
    support["slope_deg"] = np.linspace(0.5, 20.0, n_cells)
    support["marine_exposure"] = np.linspace(0.05, 0.95, n_cells)
    support["gust_factor"] = np.linspace(1.3, 2.0, n_cells)
    return support


def _chem_frame(met: pd.DataFrame) -> pd.DataFrame:
    """Chemistry deposition keyed to the met frame's (cell, date) pairs.

    Values are a deterministic function of the cell id and the date, not
    of row position. A sequentially-seeded RNG would give a single-cell
    subset different numbers from the same cell's rows in the full frame,
    which would make the cell-independence tests fail on the fixture
    rather than on the pipeline.
    """
    chem = met[["h3_index_res9", "date"]].copy()
    cell_seed = chem["h3_index_res9"].str.extract(r"8928308(\d{4})")[0].astype(int)
    day = pd.to_datetime(chem["date"]).dt.dayofyear
    phase = (cell_seed * 7 + day * 13) % 97 / 97.0
    chem["chloride_dry_mg_m2_day"] = 0.5 + 3.5 * phase
    chem["chloride_wet_mg_m2_day"] = 0.2 + 1.8 * ((phase * 3) % 1.0)
    chem["chloride_total_mg_m2_day"] = 1.0 + 5.0 * ((phase * 5) % 1.0)
    chem["chloride_concentration_mg_l"] = 1.0 + 8.0 * ((phase * 7) % 1.0)
    chem["sulfur_dry_mg_m2_day"] = 0.1 + 0.9 * ((phase * 11) % 1.0)
    chem["sulfur_nitrogen_wet_mg_m2_day"] = 0.1 + 0.5 * ((phase * 13) % 1.0)
    return chem


def _run_thermal_sag(pipeline, met, support):
    """Thermal sag takes the wind gold as a third argument.

    Passed as None here on purpose: the panel contracts are about batching,
    and the met fallback exercises the same code path with one less moving
    part. The wind-gold branch is covered in the pipeline tests.
    """
    return pipeline.run(met, support, None)


def _run_wind_fatigue(pipeline, met, support):
    """Wind fatigue takes the wind gold as a third argument.

    Passed as None here on purpose: the panel contracts are about batching,
    and the met fallback exercises the same code path with one less moving
    part. The wind-gold branch is covered in the pipeline tests.
    """
    return pipeline.run(met, support, None)


def _run_salt_spray(pipeline, met, support):
    """Salt spray takes the wind gold as a third argument.

    Passed as None here on purpose: the panel contracts are about batching,
    and the met fallback exercises the same code path with one less moving
    part. The wind-gold branch is covered in the pipeline tests.
    """
    return pipeline.run(met, support, None)


def _ice_gold_frame(met: pd.DataFrame) -> pd.DataFrame:
    """Ice-load proxy keyed to the met frame's (cell, date) pairs.

    Deterministic in the cell id and the day, never in row position - a
    sequentially-seeded RNG would hand a single-cell subset different
    numbers from the same cell's rows in the full frame, and the
    cell-independence test would then fail on the fixture rather than on
    the pipeline. Values straddle the Den Hartog peak so the non-monotonic
    branch is exercised rather than a flat zero.
    """
    ice = met[["h3_index_res9", "date"]].copy()
    cell_seed = ice["h3_index_res9"].str.extract(r"8928308(\d{4})")[0].astype(int)
    day = pd.to_datetime(ice["date"]).dt.dayofyear
    phase = (cell_seed * 11 + day * 17) % 89 / 89.0
    ice["cumulative_icing_exposure_3d"] = 6.0 * phase
    return ice


def _run_galloping(pipeline, met, support):
    """Galloping takes the wind gold AND the ice gold.

    The wind gold is None so the met fallback is exercised, but the ice
    gold must be real: with no ice, onset is identically zero and every
    panel contract would pass on a frame of zeros rather than on the
    physics.
    """
    return pipeline.run(met, support, None, _ice_gold_frame(met))


def _run_corrosion(pipeline, met, support):
    """Corrosion takes the chemistry frame between met and support."""
    return pipeline.run(met, _chem_frame(met), support)


@dataclass(frozen=True)
class HazardCase:
    """One panelized hazard and what its panel contract allows to vary."""

    name: str
    pipeline: type
    #: Columns that DEPEND ON THE CELL SET - min-max normalised across the
    #: whole result frame. Empty once a hazard normalises against a fixed
    #: reference instead, which wind does as of 2026-10-22.
    domain_normalized: tuple[str, ...]
    support: object = field(default=_grid)
    runner: object = None
    #: The hazard's composite index column. SEPARATE from
    #: ``domain_normalized``, which it used to be read out of - that worked
    #: only while every index happened to be min-max normalised, and broke
    #: the moment one stopped being. One field serving two purposes is the
    #: coupling this repository keeps finding; these are now two.
    index_column: str = ""

    @property
    def index(self) -> str:
        """Index column name, falling back to the declared one."""
        if self.index_column:
            return self.index_column
        if self.domain_normalized:
            return self.domain_normalized[0]
        raise RuntimeError(
            f"{self.name} declares neither index_column nor a "
            "domain_normalized column, so its index cannot be named"
        )

    def run(self, met, support, block_size=None):
        config = self.pipeline().config.__class__()
        if block_size is not None:
            config.execution.max_cells_per_panel = block_size
        pipeline = self.pipeline(config)
        gold = (
            self.runner(pipeline, met, support)
            if self.runner is not None
            else pipeline.run(met, support)
        )
        return gold.sort_values(KEY).reset_index(drop=True)


CASES = [
    # Three globally-normalized columns: the combined index and the two
    # SPLIT ARMS added 2026-10-21. Heat and cold are opposite hazards and a
    # single scalar cannot rank both extremes at its top, so each arm gets
    # its own min-max over the frame - which makes all three functions of
    # the cell set, by design.
    HazardCase("thermal", ThermalHazardPipeline, (
        "thermal_hazard_index",
        "thermal_heat_hazard_index",
        "thermal_cold_hazard_index",
        # The pre-wind-chill cold arm, retained so the before/after of
        # building that arm on NWS wind chill sits on ONE footprint. Same
        # min-max, so same cell-set dependence.
        "thermal_cold_hazard_index_tmean",
    )),
    HazardCase("ice", IceHazardPipeline, (), index_column="ice_hazard_index"),
    HazardCase("snow", SnowHazardPipeline, (), index_column="snow_hazard_index"),
    HazardCase(
        "drought", DroughtHazardPipeline,
        # The component_* terms are the normalized inputs the composite is a
        # weighted sum of, persisted so the weights can be fitted against
        # observed outcomes. FOUR of the five are listed because they come from
        # _apply_global_normalization, which pools min/max across the panel and
        # so depends on the cell set exactly as the index does.
        #
        # component_spei_long_n is deliberately ABSENT: it comes from
        # spei_to_unit_interval, a fixed transform of a climatology-referenced
        # z-score, so it is run-invariant. Worth noticing that the fitted
        # weights put the most weight on precisely that term - the one
        # component whose value does not depend on what else was in the run.
        (
            "drought_hazard_index",
            "component_cwd_medium_n",
            "component_dryness_persistence_n",
            "component_chronic_n",
            "component_shrink_swell_n",
        ),
        support=_drought_support,
    ),
    HazardCase("soil", SoilHazardPipeline, (), index_column="hazard_index", support=_soil_support),
    HazardCase(
        # EMPTY: cell-set INDEPENDENT since its terms moved to fixed
        # references, so declaring it dependent went stale.
        "corrosion", CorrosionHazardPipeline, (),
        index_column="corrosion_hazard_index",
        support=_corrosion_support, runner=_run_corrosion,
    ),
    # WIND DECLARES NOTHING, as of 2026-10-22. Its index used to be min-max
    # normalised across the whole result frame, which made it a function of
    # the cell set - the exception this module documents. It now normalises
    # against a FIXED reference (dynamic pressure at a design-level gust),
    # so a cell's index is identical whether it is run alone or beside a
    # thousand others. That is the comparability property a hazard map
    # needs, and an empty declaration is the assertion that wind has it.
    HazardCase("wind", WindHazardPipeline, (), support=_wind_support,
               index_column="hazard_index"),
    # EMPTIED on 2026-10-22, and these three tests failing is the proof.
    # frost heave, wet-dry and galloping now normalise their index terms
    # against FIXED physical references - the heave state's own 150 mm
    # ceiling, Miner's damage of 1.0, the amplitude kernel's 8 m - and
    # their indices no longer pass through a logistic squash, so a cell's
    # index is identical whether it is run alone or beside a thousand
    # others. Three declarations went stale the moment that landed, which
    # is how this test is designed to report the change.
    HazardCase(
        "frost_heave", FrostHeaveHazardPipeline, (),
        support=_frost_heave_support,
        index_column="frost_heave_hazard_index",
    ),
    HazardCase(
        "wet_dry", WetDryHazardPipeline, (),
        support=_wet_dry_support, index_column="wet_dry_hazard_index",
    ),
    HazardCase(
        "salt_spray", SaltSprayHazardPipeline, ("salt_spray_hazard_index",),
        support=_salt_spray_support, runner=_run_salt_spray,
    ),
    HazardCase(
        "wind_fatigue", WindFatigueHazardPipeline,
        # EMPTY, and that is the positive assertion: this index is
        # cell-set INDEPENDENT since its terms moved to fixed
        # references, so declaring it dependent went stale - the
        # same test fired for frost heave, wet-dry and galloping
        # when eec7f5b did this for them.
        (),
        index_column="wind_fatigue_hazard_index",
        support=_wind_fatigue_support, runner=_run_wind_fatigue,
    ),
    HazardCase(
        "thermal_sag", ThermalSagHazardPipeline,
        # EMPTY, and that is the positive assertion: this index is
        # cell-set INDEPENDENT since its terms moved to fixed
        # references, so declaring it dependent went stale - the
        # same test fired for frost heave, wet-dry and galloping
        # when eec7f5b did this for them.
        (),
        index_column="thermal_sag_hazard_index",
        support=_thermal_sag_support, runner=_run_thermal_sag,
    ),
    HazardCase(
        "galloping", GallopingHazardPipeline, (),
        support=_galloping_support, runner=_run_galloping,
        index_column="galloping_hazard_index",
    ),
]
IDS = [c.name for c in CASES]


def _assert_matches(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    skip: tuple[str, ...] = RUN_METADATA_COLUMNS,
) -> None:
    """Assert every column matches bitwise, ignoring ``skip``."""
    assert list(left.columns) == list(right.columns)
    assert len(left) == len(right)
    for column in left.columns:
        if column in skip:
            continue
        a, b = left[column], right[column]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            av = a.to_numpy(np.float64)
            bv = b.to_numpy(np.float64)
            assert np.array_equal(np.isnan(av), np.isnan(bv)), (
                f"column {column!r}: NaN mask differs"
            )
            np.testing.assert_array_equal(
                av[~np.isnan(av)], bv[~np.isnan(bv)],
                err_msg=f"column {column!r} differs",
            )
        else:
            same = (a.astype(str) == b.astype(str)) | (a.isna() & b.isna())
            assert same.all(), f"column {column!r} differs"


def _differing_columns(left: pd.DataFrame, right: pd.DataFrame) -> set[str]:
    out = set()
    for column in left.columns:
        if column in RUN_METADATA_COLUMNS:
            continue
        a, b = left[column], right[column]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            av, bv = a.to_numpy(np.float64), b.to_numpy(np.float64)
            if not np.array_equal(np.isnan(av), np.isnan(bv)) or not np.array_equal(
                av[~np.isnan(av)], bv[~np.isnan(bv)],
            ):
                out.add(column)
        elif not ((a.astype(str) == b.astype(str)) | (a.isna() & b.isna())).all():
            out.add(column)
    return out


@pytest.mark.unit
@pytest.mark.parametrize("case", CASES, ids=IDS)
class TestPanelBatchingIsResultNeutral:
    @pytest.mark.parametrize("block_size", [1, 2, 3, 5, 6, 50, 4096])
    def test_panel_size_never_changes_results(
        self, case: HazardCase, block_size: int,
    ) -> None:
        """Every column, including the domain-normalized index."""
        met, support = _met(6, 120), case.support(6)
        _assert_matches(
            case.run(met, support, block_size), case.run(met, support),
        )

    @pytest.mark.parametrize("block_size", [1, 2, 4, 4096])
    def test_panel_size_neutral_with_ragged_date_axes(
        self, case: HazardCase, block_size: int,
    ) -> None:
        """Ragged coverage already splits panels; capping must still not matter."""
        met, support = _met(6, 120, ragged=True), case.support(6)
        _assert_matches(
            case.run(met, support, block_size), case.run(met, support),
        )

    def test_ragged_cells_keep_their_own_record_lengths(
        self, case: HazardCase,
    ) -> None:
        met, support = _met(6, 120, ragged=True), case.support(6)
        gold = case.run(met, support)
        assert (
            gold.groupby("h3_index_res9").size().to_dict()
            == met.groupby("h3_index_res9").size().to_dict()
        )


@pytest.mark.unit
@pytest.mark.parametrize("case", CASES, ids=IDS)
class TestPanelCellIndependence:
    def test_cell_physics_matches_running_that_cell_alone(
        self, case: HazardCase,
    ) -> None:
        """A cell's physics must not depend on its panel neighbours.

        This is the core guarantee of the panel rewrite: every cell in a
        panel advances through the same vectorized calls, so a bug that
        let one cell's values bleed into another would show up here and
        nowhere else.
        """
        n_cells = 5
        met, support = _met(n_cells, 150), case.support(n_cells)
        panel = case.run(met, support)
        skip = RUN_METADATA_COLUMNS + case.domain_normalized
        for i in range(n_cells):
            cell = _cell(i)
            alone = case.run(
                met[met["h3_index_res9"] == cell],
                support[support["h3_index_res9"] == cell],
            )
            _assert_matches(
                panel[panel["h3_index_res9"] == cell].reset_index(drop=True),
                alone,
                skip=skip,
            )

    def test_only_declared_columns_depend_on_the_cell_set(
        self, case: HazardCase,
    ) -> None:
        """Pins the domain-normalization exception.

        If a future change makes another column globally normalized, this
        fails and ``HazardCase.domain_normalized`` has to be updated
        deliberately rather than silently widening.
        """
        met, support = _met(4, 120), case.support(4)
        cell = _cell(0)
        panel = case.run(met, support)
        alone = case.run(
            met[met["h3_index_res9"] == cell],
            support[support["h3_index_res9"] == cell],
        )
        mine = panel[panel["h3_index_res9"] == cell].reset_index(drop=True)
        # SUBSET, not equality. The guard this test exists for is a column
        # becoming globally normalized without being declared - a widening.
        # Exact equality also fires on a NARROWING, and a narrowing here can
        # be pure fixture coincidence: with soil reduced to a single index
        # term, cell 0 happened to hold the global extremes of
        # ``anomaly_theta``, so min-max over that cell alone equalled
        # min-max over all four and the index came out identical. The cells
        # have different weather; cell 0 simply bounded the range.
        #
        # Declaring a column that this fixture does not happen to exercise
        # is safe. Failing to declare one is the defect. The companion test
        # below keeps the declaration from being vacuous.
        undeclared = _differing_columns(mine, alone) - set(case.domain_normalized)
        assert not undeclared, (
            f"{sorted(undeclared)} depend on the cell set but are not "
            "declared in HazardCase.domain_normalized"
        )

    def test_an_empty_declaration_means_genuine_independence(
        self, case: HazardCase,
    ) -> None:
        """An EMPTY declaration must be verified, not merely skipped.

        Four hazards - wind, ice, snow and soil - normalise their index
        against a fixed physical reference rather than the run's own
        extremes, so nothing in their output depends on the cell set and
        their declarations are empty. The companion test above then SKIPS
        them, which would leave "independent" and "never checked" looking
        identical in the output. That is the defect shape this repository
        keeps finding, so the empty case is asserted positively here.

        The property is what makes an index comparable between places and
        between runs, which is what a hazard map needs and min-max cannot
        give.
        """
        if case.domain_normalized:
            pytest.skip("this hazard declares domain-normalized columns")
        met, support = _met(4, 120), case.support(4)
        cell = _cell(0)
        panel = case.run(met, support)
        alone = case.run(
            met[met["h3_index_res9"] == cell],
            support[support["h3_index_res9"] == cell],
        )
        mine = panel[panel["h3_index_res9"] == cell].reset_index(drop=True)
        differing = _differing_columns(mine, alone)
        assert not differing, (
            f"{case.name} declares NO cell-set dependence but {sorted(differing)} "
            "changed when the cell was run alone"
        )
        # And the index specifically, named, so the failure is readable.
        np.testing.assert_allclose(
            mine[case.index].to_numpy(), alone[case.index].to_numpy(),
            equal_nan=True,
            err_msg=f"{case.name}'s {case.index} depends on the cell set",
        )

    def test_the_declared_columns_are_not_a_vacuous_declaration(
        self, case: HazardCase,
    ) -> None:
        """At least one cell must actually show the declared dependence.

        Without this, relaxing the assertion above to a subset would let a
        column stop being globally normalized and nothing would notice -
        the declaration would quietly become a list of claims about
        nothing. Every cell is tried, because which cell exposes the
        dependence is a property of the fixture rather than of the model.
        """
        if not case.domain_normalized:
            pytest.skip(
                "no domain-normalized column declared; independence is "
                "asserted positively by "
                "test_an_empty_declaration_means_genuine_independence"
            )
        n_cells = 4
        met, support = _met(n_cells, 120), case.support(n_cells)
        panel = case.run(met, support)
        exposed: set[str] = set()
        for index in range(n_cells):
            cell = _cell(index)
            alone = case.run(
                met[met["h3_index_res9"] == cell],
                support[support["h3_index_res9"] == cell],
            )
            mine = panel[panel["h3_index_res9"] == cell].reset_index(drop=True)
            exposed |= _differing_columns(mine, alone)
        missing = set(case.domain_normalized) - exposed
        assert not missing, (
            f"{sorted(missing)} are declared cell-set dependent but no cell "
            "in this fixture shows them changing. Either the declaration is "
            "stale or the fixture cannot exercise it."
        )

    def test_cell_order_in_the_input_does_not_change_results(
        self, case: HazardCase,
    ) -> None:
        n_cells = 5
        met, support = _met(n_cells, 100), case.support(n_cells)
        order = {c: i for i, c in enumerate(reversed([_cell(i) for i in range(n_cells)]))}
        met_rev = (
            met.assign(_o=met["h3_index_res9"].map(order))
            .sort_values(["_o", "date"], kind="stable")
            .drop(columns="_o")
            .reset_index(drop=True)
        )
        _assert_matches(
            case.run(met_rev, support.iloc[::-1].reset_index(drop=True)),
            case.run(met, support),
        )

    def test_cells_without_support_are_dropped_not_misaligned(
        self, case: HazardCase,
    ) -> None:
        """Dropping an unsupported cell must not shift another cell's support."""
        n_cells = 4
        met, support = _met(n_cells, 90), case.support(n_cells)
        dropped = _cell(1)
        gold = case.run(met, support[support["h3_index_res9"] != dropped])
        assert dropped not in set(gold["h3_index_res9"])
        skip = RUN_METADATA_COLUMNS + case.domain_normalized
        for i in (0, 2, 3):
            cell = _cell(i)
            alone = case.run(
                met[met["h3_index_res9"] == cell],
                support[support["h3_index_res9"] == cell],
            )
            _assert_matches(
                gold[gold["h3_index_res9"] == cell].reset_index(drop=True),
                alone,
                skip=skip,
            )
