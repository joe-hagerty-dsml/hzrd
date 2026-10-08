"""Physics and contract tests for the Flood Support hazard model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.hazards.flood import kernels
from hazard_platform.hazards.flood.config import BurstConfig, FloodHazardModelConfig
from hazard_platform.hazards.flood.pipeline import FloodHazardPipeline
from hazard_platform.hazards.flood.schemas import HAZARD_DAILY_FLOOD

CELL = "89283082803ffff"


def _met(
    n_days: int = 90,
    *,
    cell: str = CELL,
    precip: float | np.ndarray = 5.0,
    t_min: float | np.ndarray = 2.0,
    t_max: float | np.ndarray = 12.0,
    rh: float = 80.0,
    start: str = "2024-03-01",
) -> pd.DataFrame:
    dates = pd.date_range(start, periods=n_days, freq="D")
    return pd.DataFrame({
        "h3_index_res9": cell,
        "date": dates,
        "temperature_min_c": np.full(n_days, t_min, dtype=np.float64)
        if np.isscalar(t_min) else np.asarray(t_min, dtype=np.float64),
        "temperature_max_c": np.full(n_days, t_max, dtype=np.float64)
        if np.isscalar(t_max) else np.asarray(t_max, dtype=np.float64),
        "precipitation_mm": np.full(n_days, precip, dtype=np.float64)
        if np.isscalar(precip) else np.asarray(precip, dtype=np.float64),
        "relative_humidity_pct": np.full(n_days, rh, dtype=np.float64),
    })


def _support(
    *,
    cell: str = CELL,
    slope_deg: float = 3.0,
    elevation_m: float = 50.0,
    reference_elevation_m: float = 50.0,
    flow_accumulation: float = 40.0,
    hsg: str = "B",
    awc_mm: float = 150.0,
) -> pd.DataFrame:
    return pd.DataFrame([{
        "h3_index_res9": cell,
        "grid_cell_id": "cell-0",
        "h3_res7": "res7",
        "h3_res8": "res8",
        "centroid_lat": 41.82,
        "centroid_lon": -71.41,
        "slope_deg": slope_deg,
        "elevation_m": elevation_m,
        "reference_elevation_m": reference_elevation_m,
        "flow_accumulation": flow_accumulation,
        "hsg": hsg,
        "awc_mm": awc_mm,
    }])


class TestSchemaAndContract:
    def test_output_matches_registered_schema_exactly(self):
        gold = FloodHazardPipeline().run(_met(), _support())
        expected = [f.name for f in HAZARD_DAILY_FLOOD.fields]
        assert list(gold.columns) == expected

    def test_metadata_columns_are_stamped(self):
        pipeline = FloodHazardPipeline()
        gold = pipeline.run(_met(), _support(), source_forcing="scenario")
        assert (gold["run_id"] == pipeline.run_id).all()
        assert (gold["source_forcing"] == "scenario").all()
        assert (gold["model_version"] == pipeline.config.model_version).all()
        assert gold["confidence_score"].notna().all()
        assert gold["processing_timestamp"].notna().all()

    def test_index_is_bounded_to_unit_interval(self):
        rng = np.random.default_rng(7)
        gold = FloodHazardPipeline().run(
            _met(precip=rng.gamma(0.6, 20.0, 90)), _support(),
        )
        assert gold["flood_hazard_index"].between(0.0, 1.0).all()
        for col in (
            "burst_intensity", "antecedent_wetness_index",
            "inundation_susceptibility", "flood_favorability",
            "shallow_groundwater_proxy", "liquid_fraction",
            "rain_on_snow_support", "runoff_coefficient",
        ):
            assert gold[col].between(0.0, 1.0).all(), col

    def test_empty_met_returns_empty_frame(self):
        empty = _met().iloc[0:0]
        assert FloodHazardPipeline().run(empty, _support()).empty

    def test_cell_without_support_is_skipped(self):
        met = pd.concat([_met(n_days=30), _met(n_days=30, cell="8928308280bffff")])
        gold = FloodHazardPipeline().run(met, _support())
        assert set(gold["h3_index_res9"]) == {CELL}


class TestSnowpackAndMelt:
    def test_snowpack_conserves_mass(self):
        """All snowfall either melts or remains in the pack."""
        rng = np.random.default_rng(3)
        snowfall = rng.uniform(0.0, 20.0, 120)
        support = rng.uniform(0.0, 1.0, 120)
        swe_start, melt = kernels.snowpack_balance(
            snowfall, support, max_melt_rate_mm_day=15.0, initial_swe_mm=0.0,
        )
        final_pack = swe_start[-1] + snowfall[-1] - melt[-1]
        assert final_pack == pytest.approx(snowfall.sum() - melt.sum(), abs=1e-9)
        assert (swe_start >= 0.0).all()
        assert (melt >= 0.0).all()

    def test_melt_never_exceeds_available_pack(self):
        snowfall = np.array([10.0, 0.0, 0.0, 0.0])
        support = np.ones(4)
        swe_start, melt = kernels.snowpack_balance(
            snowfall, support, max_melt_rate_mm_day=100.0,
        )
        np.testing.assert_allclose(melt, [10.0, 0.0, 0.0, 0.0])
        assert (swe_start >= 0.0).all()

    def test_melt_adds_water_input_beyond_rainfall(self):
        """A cold-then-warm series releases stored snow as extra water input."""
        n = 60
        t_min = np.concatenate([np.full(30, -8.0), np.full(30, 4.0)])
        t_max = np.concatenate([np.full(30, -2.0), np.full(30, 14.0)])
        gold = FloodHazardPipeline().run(
            _met(n_days=n, precip=8.0, t_min=t_min, t_max=t_max, start="2024-01-01"),
            _support(),
        )
        cold = gold.iloc[:30]
        warm = gold.iloc[30:]
        # Snow accumulates while cold, then the pack drains once it warms.
        assert cold["snowfall_swe_mm"].sum() > 0.0
        assert warm["snowmelt_mm"].sum() > 0.0
        assert warm["snowpack_swe_mm"].iloc[-1] < cold["snowpack_swe_mm"].iloc[-1]
        # Melt makes warm-period water input exceed the rain that fell.
        assert warm["water_input_mm"].sum() > warm["liquid_precipitation_mm"].sum()

    def test_warm_series_produces_no_snowpack(self):
        gold = FloodHazardPipeline().run(
            _met(precip=10.0, t_min=12.0, t_max=24.0), _support(),
        )
        assert gold["snowpack_swe_mm"].max() == pytest.approx(0.0, abs=1e-6)
        np.testing.assert_allclose(
            gold["water_input_mm"], gold["liquid_precipitation_mm"], atol=1e-6,
        )


class TestRunoffPhysics:
    def test_clay_soil_sheds_more_than_sandy_soil(self):
        """HSG D (clay) must shed more than HSG A (sand), early and overall.

        Because the soil store drains and evapotranspires between storms,
        the sandy cell keeps recovering infiltration capacity across the
        whole series rather than filling once and shedding everything
        thereafter. So the separation holds cumulatively, not just in the
        pre-saturation response.
        """
        met = _met(precip=25.0)
        sandy = FloodHazardPipeline().run(met, _support(hsg="A"))
        clayey = FloodHazardPipeline().run(met, _support(hsg="D"))
        assert clayey["runoff_coefficient"].mean() > sandy["runoff_coefficient"].mean()
        assert (
            clayey["total_runoff_mm"].head(14).sum()
            > sandy["total_runoff_mm"].head(14).sum()
        )
        assert clayey["total_runoff_mm"].sum() > sandy["total_runoff_mm"].sum()

    def test_runoff_increases_with_water_input(self):
        light = FloodHazardPipeline().run(_met(precip=3.0), _support())
        heavy = FloodHazardPipeline().run(_met(precip=45.0), _support())
        assert heavy["total_runoff_mm"].sum() > light["total_runoff_mm"].sum()

    def test_water_balance_partitions_input_without_loss(self):
        """``W == R_surface + I + R_excess`` for every day."""
        gold = FloodHazardPipeline().run(_met(precip=30.0), _support())
        partition = (
            gold["surface_runoff_mm"]
            + gold["infiltration_mm"]
            + gold["infiltration_excess_mm"]
        )
        np.testing.assert_allclose(
            partition, gold["water_input_mm"], atol=1e-2,
        )

    def test_local_soil_store_recovers_during_a_dry_spell(self):
        """The no-upstream-hydrology fallback must dry out between storms.

        Regression guard: an earlier version only ever *added* infiltration
        to the local store, so after one wet stretch a cell stayed pinned
        at maximum saturation — and therefore maximum runoff coefficient —
        for the rest of the series. The store now drains above field
        capacity and loses water to ET, both via foundation kernels.
        """
        n = 120
        # 30 wet days, then 90 dry warm days.
        precip = np.concatenate([np.full(30, 40.0), np.zeros(90)])
        gold = FloodHazardPipeline().run(
            _met(n_days=n, precip=precip, t_min=10.0, t_max=24.0), _support(),
        )
        wet_peak = gold["saturation_persistence"].iloc[:30].max()
        dry_end = gold["saturation_persistence"].iloc[-1]
        assert wet_peak > 0.3, "storm period should wet the store"
        assert dry_end < wet_peak / 2.0, "store must recover once rain stops"
        # And the runoff coefficient relaxes with it.
        assert (
            gold["runoff_coefficient"].iloc[-1]
            < gold["runoff_coefficient"].iloc[:30].max()
        )

    def test_upstream_hydrology_saturation_is_consumed(self):
        """Supplying a saturated upstream frame raises the runoff coefficient."""
        met = _met(precip=10.0)
        dry = pd.DataFrame({
            "h3_index_res9": CELL, "date": met["date"],
            "saturation_ratio": 0.05, "drainage_mm": 0.0,
        })
        wet = pd.DataFrame({
            "h3_index_res9": CELL, "date": met["date"],
            "saturation_ratio": 0.95, "drainage_mm": 8.0,
        })
        gold_dry = FloodHazardPipeline().run(met, _support(), hydrology_df=dry)
        gold_wet = FloodHazardPipeline().run(met, _support(), hydrology_df=wet)
        assert (
            gold_wet["runoff_coefficient"].mean()
            > gold_dry["runoff_coefficient"].mean()
        )
        assert gold_wet["flood_hazard_index"].mean() > gold_dry["flood_hazard_index"].mean()


class TestTerrainSusceptibility:
    def test_valley_bottom_is_more_susceptible_than_ridge(self):
        met = _met(precip=15.0)
        valley = FloodHazardPipeline().run(
            met, _support(elevation_m=10.0, reference_elevation_m=100.0),
        )
        ridge = FloodHazardPipeline().run(
            met, _support(elevation_m=190.0, reference_elevation_m=100.0),
        )
        assert (
            valley["inundation_susceptibility"].mean()
            > ridge["inundation_susceptibility"].mean()
        )

    def test_gentle_slope_is_more_susceptible_than_steep(self):
        met = _met(precip=15.0)
        flat = FloodHazardPipeline().run(met, _support(slope_deg=0.5))
        steep = FloodHazardPipeline().run(met, _support(slope_deg=25.0))
        assert (
            flat["inundation_susceptibility"].mean()
            > steep["inundation_susceptibility"].mean()
        )

    def test_higher_flow_accumulation_concentrates_more_water(self):
        met = _met(precip=20.0)
        low = FloodHazardPipeline().run(met, _support(flow_accumulation=5.0))
        high = FloodHazardPipeline().run(met, _support(flow_accumulation=200.0))
        assert (
            high["flow_concentration_mm"].mean() > low["flow_concentration_mm"].mean()
        )
        assert high["ponding_proxy_mm"].mean() > low["ponding_proxy_mm"].mean()


class TestBurstIntensity:
    def test_worst_duration_governs(self):
        """A short intense burst and a long soaking both register."""
        short = np.zeros(30)
        short[15] = 60.0          # single-day cloudburst
        long_soak = np.full(30, 20.0)  # sustained week-scale accumulation

        cfg_windows = [1, 3, 7]
        thresholds = [50.0, 90.0, 140.0]

        def burst_for(series: np.ndarray) -> np.ndarray:
            windows = [kernels.rolling_water_input(series, w) for w in cfg_windows]
            return kernels.burst_intensity(windows, thresholds)

        assert burst_for(short).max() == pytest.approx(1.0)
        assert burst_for(long_soak).max() == pytest.approx(1.0)

    def test_burst_is_monotonic_in_water_input(self):
        base = np.full(30, 10.0)
        windows = [1, 3, 7]
        thresholds = [50.0, 90.0, 140.0]
        low = kernels.burst_intensity(
            [kernels.rolling_water_input(base, w) for w in windows], thresholds,
        )
        high = kernels.burst_intensity(
            [kernels.rolling_water_input(base * 3.0, w) for w in windows], thresholds,
        )
        assert (high >= low).all()
        assert high.sum() > low.sum()

    def test_mismatched_window_and_threshold_lengths_are_rejected(self):
        with pytest.raises(ValueError, match="same length"):
            kernels.burst_intensity([np.zeros(5)], [1.0, 2.0])

    def test_config_rejects_mismatched_burst_lengths(self):
        with pytest.raises(ValueError, match="same length"):
            BurstConfig(window_days=[1, 3], threshold_mm=[50.0])


class TestRainOnSnowAndIndex:
    def test_rain_on_snow_amplifies_the_index(self):
        ros = np.array([0.0, 0.5, 1.0])
        amp = kernels.rain_on_snow_amplification(ros, max_amplification=0.35)
        np.testing.assert_allclose(amp, [1.0, 1.175, 1.35])

        z = np.full(3, 0.5)
        idx = kernels.flood_hazard_index(
            z, z, z, z, z, z,
            ros_amplification=amp,
            w_runoff=1.0, w_burst=1.0, w_antecedent=1.0,
            w_susceptibility=1.0, w_ponding=1.0, w_groundwater=1.0,
            scale=6.0, center=0.5,
        )
        assert idx[0] < idx[1] < idx[2]

    def test_index_rises_with_storm_severity(self):
        light = FloodHazardPipeline().run(_met(precip=2.0), _support())
        heavy = FloodHazardPipeline().run(_met(precip=60.0), _support())
        assert heavy["flood_hazard_index"].mean() > light["flood_hazard_index"].mean()

    def test_chronic_functional_is_monotonically_increasing(self):
        gold = FloodHazardPipeline().run(_met(precip=15.0), _support())
        chronic = gold["chronic_flood_functional"].to_numpy()
        assert (np.diff(chronic) >= -1e-9).all()

    def test_weights_are_renormalized(self):
        """Doubling every weight leaves the index unchanged."""
        base = FloodHazardModelConfig()
        scaled = FloodHazardModelConfig()
        hi = scaled.hazard_index
        for field in (
            "w_runoff", "w_burst", "w_antecedent",
            "w_susceptibility", "w_ponding", "w_groundwater",
        ):
            setattr(hi, field, getattr(hi, field) * 2.0)

        met, support = _met(precip=18.0), _support()
        np.testing.assert_allclose(
            FloodHazardPipeline(base).run(met, support)["flood_hazard_index"],
            FloodHazardPipeline(scaled).run(met, support)["flood_hazard_index"],
            atol=1e-9,
        )


class TestSusceptibilityKernel:
    def test_susceptibility_is_bounded_and_oriented(self):
        twi = np.array([0.0, 6.0, 12.0, 20.0])
        relief = np.array([1.0, 0.0, -0.5, -1.0])
        slope = np.array([30.0, 10.0, 3.0, 0.0])
        out = kernels.inundation_susceptibility(
            twi, relief, slope,
            twi_reference=12.0, slope_reference_deg=15.0,
            w_twi=0.45, w_relief=0.35, w_slope=0.20,
        )
        assert ((out >= 0.0) & (out <= 1.0)).all()
        # Monotonic across the jointly-worsening gradient.
        assert (np.diff(out) > 0).all()


# ---------------------------------------------------------------------------
# Panel execution model
# ---------------------------------------------------------------------------
#
# Cells are processed in panels of shape (n_cells, n_days). Panels are a
# batching strategy only: `execution.max_cells_per_block` and the way
# ragged date coverage splits cells across panels must never change a
# result. These tests pin that, and pin which columns are cell-local (all
# of them but `flood_hazard_index`, which is min-max normalized across
# the whole domain by design).

# Set by the run itself, expected to differ between any two runs.
_RUN_METADATA_COLUMNS = (
    "run_id",
    "processing_timestamp",
    "forecast_issue_time",
    "forecast_valid_time",
    "forecast_horizon_hours",
)

# Normalized against the whole result frame, so it is a function of the
# cell set, not of one cell's forcing. See _apply_global_normalization.
_DOMAIN_NORMALIZED_COLUMNS = ("flood_hazard_index",)

_KEY = ["h3_index_res9", "date"]


def _panel_cell(i: int) -> str:
    return f"8928308{i:04d}ffff"


def _multi_cell_inputs(
    n_cells: int = 6,
    n_days: int = 120,
    *,
    ragged: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Varied per-cell forcing and support, seeded for reproducibility.

    With ``ragged=True`` the cells get three different record lengths, so
    they cannot all share one date axis.
    """
    rng = np.random.default_rng(2024)
    all_dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    met_parts, support_rows = [], []
    for i in range(n_cells):
        dates = all_dates[: n_days - 19 * (i % 3)] if ragged else all_dates
        k = len(dates)
        # A seasonal cycle crossing 0 C, so snow accumulation, melt and
        # rain-on-snow all occur somewhere in the record.
        t_mean = 6.0 - 11.0 * np.cos(2 * np.pi * np.arange(k) / 365.25)
        t_mean += rng.normal(0.0, 3.0, k)
        met_parts.append(pd.DataFrame({
            "h3_index_res9": _panel_cell(i),
            "date": dates,
            "temperature_min_c": t_mean - 5.0,
            "temperature_max_c": t_mean + 5.0,
            # Intermittent gamma storms: wet bursts separated by dry
            # spells, which exercises both the wetting and the drainage/ET
            # recovery branch of the local soil store.
            "precipitation_mm": rng.gamma(0.5, 9.0, k) * (rng.random(k) < 0.4),
            "relative_humidity_pct": np.clip(rng.normal(78.0, 10.0, k), 20.0, 100.0),
        }))
        support_rows.append({
            "h3_index_res9": _panel_cell(i),
            "grid_cell_id": f"cell-{i}",
            "h3_res7": "res7",
            "h3_res8": "res8",
            "centroid_lat": 41.5 + 0.01 * i,
            "centroid_lon": -71.5 + 0.01 * i,
            "slope_deg": float(rng.uniform(0.2, 28.0)),
            "elevation_m": float(rng.uniform(2.0, 300.0)),
            "reference_elevation_m": 50.0,
            "flow_accumulation": float(rng.uniform(1.0, 500.0)),
            "hsg": "ABCD"[i % 4],
            "awc_mm": float(rng.uniform(60.0, 220.0)),
        })
    return (
        pd.concat(met_parts, ignore_index=True),
        pd.DataFrame(support_rows),
    )


def _run(met, support, block_size=None, **kwargs) -> pd.DataFrame:
    config = FloodHazardModelConfig()
    if block_size is not None:
        config.execution.max_cells_per_block = block_size
    gold = FloodHazardPipeline(config).run(met, support, **kwargs)
    return gold.sort_values(_KEY).reset_index(drop=True)


def _assert_frames_match(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    skip: tuple[str, ...] = _RUN_METADATA_COLUMNS,
) -> None:
    """Assert every column matches, ignoring ``skip``."""
    assert list(left.columns) == list(right.columns)
    assert len(left) == len(right)
    for column in left.columns:
        if column in skip:
            continue
        a, b = left[column], right[column]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            np.testing.assert_allclose(
                a.to_numpy(np.float64), b.to_numpy(np.float64),
                rtol=1e-9, atol=1e-12, equal_nan=True,
                err_msg=f"column {column!r} differs",
            )
        else:
            assert (a.astype(str) == b.astype(str)).all(), f"column {column!r} differs"


@pytest.mark.unit
class TestPanelBatchingIsResultNeutral:
    @pytest.mark.parametrize("block_size", [1, 2, 3, 5, 6, 7, 50, 4096])
    def test_block_size_never_changes_results(self, block_size: int) -> None:
        """Every column, including the domain-normalized index."""
        met, support = _multi_cell_inputs()
        _assert_frames_match(_run(met, support, block_size), _run(met, support))

    @pytest.mark.parametrize("block_size", [1, 2, 4, 4096])
    def test_block_size_neutral_with_ragged_date_axes(
        self, block_size: int,
    ) -> None:
        """Ragged coverage already splits panels; capping must still not matter."""
        met, support = _multi_cell_inputs(ragged=True)
        _assert_frames_match(_run(met, support, block_size), _run(met, support))

    def test_ragged_cells_keep_their_own_record_lengths(self) -> None:
        met, support = _multi_cell_inputs(n_cells=6, n_days=120, ragged=True)
        gold = _run(met, support)
        per_cell = gold.groupby("h3_index_res9").size()
        expected = met.groupby("h3_index_res9").size()
        assert per_cell.to_dict() == expected.to_dict()
        assert set(per_cell) == {120, 101, 82}

    def test_zero_block_size_is_clamped_not_fatal(self) -> None:
        """``max_cells_per_block`` is floored at 1 rather than dividing by zero."""
        met, support = _multi_cell_inputs(n_cells=3, n_days=60)
        config = FloodHazardModelConfig()
        config.execution.max_cells_per_block = 1
        reference = FloodHazardPipeline(config).run(met, support)
        # Pydantic's ge=1 rejects 0 up front; the pipeline's own max(...,1)
        # guard is what protects a config mutated after construction.
        config.execution.max_cells_per_block = 0
        got = FloodHazardPipeline(config).run(met, support)
        assert len(got) == len(reference)


@pytest.mark.unit
class TestPanelCellIndependence:
    def test_cell_physics_matches_running_that_cell_alone(self) -> None:
        """A cell's physics must not depend on its panel neighbours.

        This is the core guarantee of the panel rewrite: the snowpack,
        runoff-balance and groundwater recursions advance every cell in
        lockstep, so a bug that let one cell's state bleed into another
        would show up here and nowhere else.
        """
        met, support = _multi_cell_inputs(n_cells=5, n_days=150)
        panel = _run(met, support)
        skip = _RUN_METADATA_COLUMNS + _DOMAIN_NORMALIZED_COLUMNS
        for i in range(5):
            cell = _panel_cell(i)
            alone = _run(
                met[met["h3_index_res9"] == cell],
                support[support["h3_index_res9"] == cell],
            )
            _assert_frames_match(
                panel[panel["h3_index_res9"] == cell].reset_index(drop=True),
                alone,
                skip=skip,
            )

    def test_only_the_hazard_index_depends_on_the_cell_set(self) -> None:
        """Pins the exception above: exactly one column is domain-wide.

        If a future change makes another column globally normalized, this
        fails and the skip list has to be updated deliberately.
        """
        met, support = _multi_cell_inputs(n_cells=4, n_days=120)
        cell = _panel_cell(0)
        panel = _run(met, support)
        alone = _run(
            met[met["h3_index_res9"] == cell],
            support[support["h3_index_res9"] == cell],
        )
        mine = panel[panel["h3_index_res9"] == cell].reset_index(drop=True)

        differing = set()
        for column in mine.columns:
            if column in _RUN_METADATA_COLUMNS:
                continue
            a, b = mine[column], alone[column]
            if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
                if not np.allclose(
                    a.to_numpy(np.float64), b.to_numpy(np.float64),
                    rtol=1e-9, atol=1e-12, equal_nan=True,
                ):
                    differing.add(column)
            elif (a.astype(str) != b.astype(str)).any():
                differing.add(column)
        assert differing == set(_DOMAIN_NORMALIZED_COLUMNS)

    def test_cell_order_in_the_input_does_not_change_per_cell_results(self) -> None:
        met, support = _multi_cell_inputs(n_cells=5, n_days=100)
        reversed_cells = list(reversed(support["h3_index_res9"].tolist()))
        order = {c: i for i, c in enumerate(reversed_cells)}
        met_rev = (
            met.assign(_o=met["h3_index_res9"].map(order))
            .sort_values(["_o", "date"], kind="stable")
            .drop(columns="_o")
            .reset_index(drop=True)
        )
        support_rev = support.iloc[::-1].reset_index(drop=True)
        _assert_frames_match(_run(met_rev, support_rev), _run(met, support))

    def test_cells_without_support_are_dropped_not_misaligned(self) -> None:
        """Dropping an unsupported cell must not shift another cell's support."""
        met, support = _multi_cell_inputs(n_cells=4, n_days=90)
        dropped = _panel_cell(1)
        partial_support = support[support["h3_index_res9"] != dropped]
        gold = _run(met, partial_support)
        assert dropped not in set(gold["h3_index_res9"])
        skip = _RUN_METADATA_COLUMNS + _DOMAIN_NORMALIZED_COLUMNS
        for i in (0, 2, 3):
            cell = _panel_cell(i)
            alone = _run(
                met[met["h3_index_res9"] == cell],
                support[support["h3_index_res9"] == cell],
            )
            _assert_frames_match(
                gold[gold["h3_index_res9"] == cell].reset_index(drop=True),
                alone,
                skip=skip,
            )


@pytest.mark.unit
class TestTheMeasuredTwiWins:
    """A ``twi`` column in the support beats one derived from flow accumulation.

    ``sources.dem`` computes ln(a/tan b) with ``a`` as specific catchment area
    in metres, which is the defined quantity. The fallback feeds raw cell
    counts to the same formula - dimensionally wrong, though monotone in them -
    and in a mock run those counts come from a proxy whose rank correlation
    with routed flow is -0.007 over 37,762 cells. These are not two
    calibrations of one thing; one of them is TWI.
    """

    @staticmethod
    def _with_twi(twi: float | np.ndarray, **kwargs) -> pd.DataFrame:
        support = _support(**kwargs)
        support["twi"] = twi
        return support

    def test_a_measured_twi_changes_the_susceptibility(self) -> None:
        met = _met()
        derived = FloodHazardPipeline().run(met, _support())
        # 14.0 is inside the range sources.dem produces on Rhode Island
        # (p1 7.29 to p99 14.91) and well above the derived value here.
        measured = FloodHazardPipeline().run(met, self._with_twi(14.0))
        assert (
            measured["inundation_susceptibility"].iloc[0]
            > derived["inundation_susceptibility"].iloc[0]
        )

    def test_the_measured_value_is_used_not_merely_blended(self) -> None:
        """Two supports differing only in flow accumulation must give the same
        susceptibility once a measured TWI is supplied."""
        met = _met()
        low = FloodHazardPipeline().run(
            met, self._with_twi(11.0, flow_accumulation=4.0),
        )
        high = FloodHazardPipeline().run(
            met, self._with_twi(11.0, flow_accumulation=400.0),
        )
        assert low["inundation_susceptibility"].iloc[0] == pytest.approx(
            high["inundation_susceptibility"].iloc[0],
        )

    def test_an_absent_twi_column_falls_back(self) -> None:
        """Mock and offline runs carry no measured TWI and must still work."""
        support = _support()
        assert "twi" not in support.columns
        gold = FloodHazardPipeline().run(_met(), support)
        assert gold["inundation_susceptibility"].notna().all()

    def test_a_nan_twi_falls_back_for_that_cell(self) -> None:
        """``dem.cell_terrain`` is an outer join, so a cell can legitimately
        have an elevation and no routed hydrology. That must fall back, not
        produce a NaN susceptibility."""
        gold = FloodHazardPipeline().run(
            _met(), self._with_twi(float("nan")),
        )
        derived = FloodHazardPipeline().run(_met(), _support())
        assert gold["inundation_susceptibility"].notna().all()
        assert gold["inundation_susceptibility"].iloc[0] == pytest.approx(
            derived["inundation_susceptibility"].iloc[0],
        )

    def test_one_nan_cell_does_not_void_the_measured_ones(self) -> None:
        """A NaN in a vectorised panel is the kind of thing that spreads."""
        met = pd.concat([
            _met(cell=_panel_cell(0)), _met(cell=_panel_cell(1)),
        ], ignore_index=True)
        support = pd.concat([
            self._with_twi(float("nan"), cell=_panel_cell(0)),
            self._with_twi(14.0, cell=_panel_cell(1)),
        ], ignore_index=True)
        measured_both = pd.concat([
            self._with_twi(14.0, cell=_panel_cell(0)),
            self._with_twi(14.0, cell=_panel_cell(1)),
        ], ignore_index=True)
        mixed = FloodHazardPipeline().run(met, support)
        clean = FloodHazardPipeline().run(met, measured_both)
        assert mixed["inundation_susceptibility"].notna().all()
        second = mixed[mixed["h3_index_res9"] == _panel_cell(1)]
        reference = clean[clean["h3_index_res9"] == _panel_cell(1)]
        assert second["inundation_susceptibility"].iloc[0] == pytest.approx(
            reference["inundation_susceptibility"].iloc[0],
        )

    def test_the_reference_is_reachable_on_measured_values(self) -> None:
        """Measured on 6,959 Rhode Island res-8 cells, 12.0 sits at the 92.4th
        percentile of the measured TWI and at the 100th of the proxy's - so
        under the proxy the TWI term could never express its top value."""
        reference = FloodHazardModelConfig().terrain.twi_reference
        assert 7.29 < reference < 14.91
