"""Physics and contract tests for the Thermal Sag Support hazard model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.hazards.thermal_sag import kernels
from hazard_platform.hazards.thermal_sag.config import ThermalSagHazardModelConfig
from hazard_platform.hazards.thermal_sag.pipeline import ThermalSagHazardPipeline
from hazard_platform.hazards.thermal_sag.schemas import HAZARD_DAILY_THERMAL_SAG

CELL = "89283082803ffff"

# Solver settings matching the config defaults, for direct kernel calls.
BALANCE = {
    "natural_coefficient": 3.6,
    "forced_coefficient": 2.1,
    "forced_exponent": 0.6,
    "emissivity": 0.5,
    "absorptivity": 0.5,
    "resistance_ohm_per_m_at_20c": 7.0e-5,
    "temperature_coefficient": 0.004,
    "iterations": 30,
    "relaxation": 0.5,
    "max_rise_c": 120.0,
}


def _met(
    n_days: int = 180,
    *,
    cell: str = CELL,
    t_max: float | np.ndarray = 34.0,
    wind: float | np.ndarray = 1.0,
    direction: float | np.ndarray = 0.0,
    radiation: float | np.ndarray = 900.0,
    start: str = "2024-05-01",
) -> pd.DataFrame:
    dates = pd.date_range(start, periods=n_days, freq="D")

    def _arr(value: float | np.ndarray) -> np.ndarray:
        return (np.full(n_days, value, dtype=np.float64)
                if np.isscalar(value) else np.asarray(value, dtype=np.float64))

    tx = _arr(t_max)
    return pd.DataFrame({
        "h3_index_res9": cell,
        "date": dates,
        "temperature_min_c": tx - 10.0,
        "temperature_max_c": tx,
        "wind_speed_mps": _arr(wind),
        "wind_direction_deg": _arr(direction),
        "radiation_wm2": _arr(radiation),
    })


def _support(
    *,
    cell: str = CELL,
    span_m: float = 250.0,
    attachment_height_m: float | None = None,
    design_clearance_m: float = 7.0,
    line_bearing_deg: float = 90.0,
    current_a: float = 600.0,
) -> pd.DataFrame:
    # Height tracks span unless overridden, so every default configuration
    # is buildable. A long span on a low structure would read as violating
    # before any heating and is not a real design.
    if attachment_height_m is None:
        attachment_height_m = 11.0 + 0.030 * span_m
    return pd.DataFrame([{
        "h3_index_res9": cell,
        "grid_cell_id": "cell-0",
        "h3_res7": "res7",
        "h3_res8": "res8",
        "centroid_lat": 40.0,
        "centroid_lon": -75.0,
        "span_m": span_m,
        "attachment_height_m": attachment_height_m,
        "design_clearance_m": design_clearance_m,
        "conductor_diameter_m": 0.028,
        "line_bearing_deg": line_bearing_deg,
        "current_a": current_a,
    }])


def _conductor_temp(**kwargs) -> float:
    """Single-point conductor temperature from the kernel."""
    return float(
        kernels.conductor_temperature(
            np.array([kwargs.pop("t_air", 34.0)]),
            np.array([kwargs.pop("wind", 1.0)]),
            np.array([kwargs.pop("direction_factor", 1.0)]),
            np.array([kwargs.pop("radiation", 900.0)]),
            np.array([kwargs.pop("current", 600.0)]),
            np.array([kwargs.pop("diameter", 0.028)]),
            **BALANCE,
        )["temperature_c"][0],
    )


@pytest.mark.unit
class TestSchemaAndContract:
    def test_output_matches_registered_schema_exactly(self) -> None:
        gold = ThermalSagHazardPipeline().run(_met(), _support())
        assert list(gold.columns) == [
            f.name for f in HAZARD_DAILY_THERMAL_SAG.fields
        ]

    def test_row_count_matches_input(self) -> None:
        gold = ThermalSagHazardPipeline().run(_met(n_days=120), _support())
        assert len(gold) == 120

    def test_empty_input_returns_empty_frame(self) -> None:
        assert ThermalSagHazardPipeline().run(_met().iloc[:0], _support()).empty

    def test_cell_without_support_is_skipped(self) -> None:
        gold = ThermalSagHazardPipeline().run(
            _met(), _support(cell="89283082807ffff"),
        )
        assert gold.empty

    def test_index_is_bounded(self) -> None:
        gold = ThermalSagHazardPipeline().run(_met(), _support())
        assert gold["thermal_sag_hazard_index"].between(0.0, 1.0).all()


@pytest.mark.unit
class TestHeatBalanceSolve:
    """The balance is implicit, so convergence has to be demonstrated."""

    def test_residual_is_driven_to_zero(self) -> None:
        got = kernels.conductor_temperature(
            np.array([15.0, 25.0, 35.0, 45.0]),
            np.array([0.0, 0.5, 3.0, 12.0]),
            np.ones(4),
            np.array([200.0, 600.0, 1000.0, 1200.0]),
            np.array([0.0, 400.0, 800.0, 1200.0]),
            np.full(4, 0.028),
            **BALANCE,
        )
        assert np.all(np.abs(got["residual_w_m"]) < 1e-4)

    def test_pipeline_reports_a_converged_residual(self) -> None:
        gold = ThermalSagHazardPipeline().run(_met(), _support())
        assert gold["heat_balance_residual_w_m"].abs().max() < 1e-4

    def test_no_load_no_sun_means_no_rise(self) -> None:
        got = kernels.conductor_temperature(
            np.array([20.0]), np.array([2.0]), np.ones(1),
            np.array([0.0]), np.array([0.0]), np.array([0.028]),
            **BALANCE,
        )
        assert got["rise_c"][0] == pytest.approx(0.0, abs=1e-6)

    def test_rise_is_capped(self) -> None:
        got = kernels.conductor_temperature(
            np.array([40.0]), np.array([0.0]), np.ones(1),
            np.array([1400.0]), np.array([5000.0]), np.array([0.028]),
            **{**BALANCE, "max_rise_c": 50.0},
        )
        assert got["rise_c"][0] == pytest.approx(50.0)


@pytest.mark.unit
class TestWindIsProtective:
    """The third sign on wind in this platform, and the headline claim."""

    def test_conductor_temperature_falls_with_wind(self) -> None:
        temps = [_conductor_temp(wind=u) for u in (0.0, 0.5, 1.0, 2.0, 5.0, 10.0)]
        assert temps == sorted(temps, reverse=True)
        assert temps[0] - temps[-1] > 30.0

    def test_cooling_is_steepest_near_calm(self) -> None:
        """The sub-unity exponent: the FIRST m/s matters most.

        This is why the dangerous regime is near-calm rather than merely
        windless, and why a model linear in wind mis-ranks quiet days.
        """
        t0, t1, t5, t6 = (_conductor_temp(wind=u) for u in (0.0, 1.0, 5.0, 6.0))
        first_ms = t0 - t1
        sixth_ms = t5 - t6
        assert first_ms > 5.0 * sixth_ms

    def test_a_hotter_breezier_day_is_safer_than_a_cooler_calm_one(self) -> None:
        """The inversion an air-temperature model cannot express."""
        hot_breezy = _conductor_temp(t_air=40.0, wind=5.0)
        mild_calm = _conductor_temp(t_air=33.0, wind=0.3)
        assert mild_calm > hot_breezy + 20.0

    def test_pipeline_ranks_the_calm_day_worse(self) -> None:
        breezy = ThermalSagHazardPipeline().run(
            _met(n_days=120, t_max=40.0, wind=5.0), _support(),
        )
        calm = ThermalSagHazardPipeline().run(
            _met(n_days=120, t_max=33.0, wind=0.3), _support(),
        )
        assert (
            calm["conductor_temperature_c"].max()
            > breezy["conductor_temperature_c"].max()
        )
        assert calm["sag_m"].max() > breezy["sag_m"].max()

    def test_calm_index_is_high_when_still(self) -> None:
        got = kernels.calm_index(
            np.array([0.0, 2.0, 10.0]), reference_mps=2.0,
        )
        assert got[0] == pytest.approx(1.0)
        assert got[1] == pytest.approx(0.5)
        assert got[2] < 0.2


@pytest.mark.unit
class TestWindDirection:
    def test_crosswind_cools_more_than_parallel(self) -> None:
        cross, parallel = kernels.wind_direction_factor(
            np.array([0.0, 90.0]), np.full(2, 90.0), parallel_floor=0.35,
        )
        assert cross == pytest.approx(1.0)
        assert parallel == pytest.approx(0.35)

    def test_a_parallel_wind_still_cools_somewhat(self) -> None:
        cross = _conductor_temp(direction_factor=1.0, wind=3.0)
        parallel = _conductor_temp(direction_factor=0.35, wind=3.0)
        still = _conductor_temp(direction_factor=1.0, wind=0.0)
        assert cross < parallel < still

    def test_orientation_alone_changes_the_pipeline_answer(self) -> None:
        """Two identical circuits can run tens of degrees apart."""
        crosswind = ThermalSagHazardPipeline().run(
            _met(n_days=90, wind=3.0, direction=0.0),
            _support(line_bearing_deg=90.0),
        )
        alongwind = ThermalSagHazardPipeline().run(
            _met(n_days=90, wind=3.0, direction=90.0),
            _support(line_bearing_deg=90.0),
        )
        assert (
            alongwind["conductor_temperature_c"].max()
            > crosswind["conductor_temperature_c"].max()
        )


@pytest.mark.unit
class TestGeometryDecidesViolations:
    """Clearance is a threshold on geometry, not on temperature."""

    def test_sag_grows_with_span_at_fixed_temperature(self) -> None:
        elongation = np.full(3, 1.5e-3)
        sags = kernels.sag_from_temperature(
            np.array([120.0, 250.0, 400.0]), elongation,
            reference_sag_fraction=0.025,
        )
        assert sags[0] < sags[1] < sags[2]

    def test_identical_weather_ranks_differently_on_span(self) -> None:
        """The claim: same conductor temperature, opposite verdicts."""
        met = _met(n_days=90)
        short = ThermalSagHazardPipeline().run(met, _support(span_m=120.0))
        long_ = ThermalSagHazardPipeline().run(met, _support(span_m=400.0))
        # Conductor temperature is a weather-and-loading property, so it is
        # the same on both spans.
        assert short["conductor_temperature_c"].max() == pytest.approx(
            long_["conductor_temperature_c"].max(), rel=1e-6,
        )
        # The verdict is not.
        assert long_["sag_m"].max() > short["sag_m"].max()
        assert (
            long_["clearance_margin_m"].min() < short["clearance_margin_m"].min()
        )

    def test_a_taller_structure_recovers_the_margin(self) -> None:
        met = _met(n_days=90)
        low = ThermalSagHazardPipeline().run(
            met, _support(span_m=350.0, attachment_height_m=15.0),
        )
        high = ThermalSagHazardPipeline().run(
            met, _support(span_m=350.0, attachment_height_m=30.0),
        )
        assert low["clearance_violation_risk"].max() > 0.5
        assert high["clearance_violation_risk"].max() < 0.01

    def test_clearance_and_margin_are_consistent(self) -> None:
        clearance = kernels.ground_clearance(
            np.array([20.0]), np.array([8.0]),
        )
        assert clearance[0] == pytest.approx(12.0)
        margin = kernels.clearance_margin(clearance, np.array([7.0]))
        assert margin[0] == pytest.approx(5.0)

    def test_violation_risk_is_a_half_at_zero_margin(self) -> None:
        got = kernels.clearance_violation_risk(
            np.array([-2.0, 0.0, 2.0]), scale_m=0.5,
        )
        assert got[1] == pytest.approx(0.5)
        assert got[0] > 0.95
        assert got[2] < 0.05


@pytest.mark.unit
class TestLoadingAndSolar:
    def test_joule_heating_scales_with_current_squared(self) -> None:
        got = kernels.joule_heating(
            np.array([300.0, 600.0]), np.full(2, 20.0),
            resistance_ohm_per_m_at_20c=7.0e-5,
            temperature_coefficient=0.004,
        )
        assert got[1] == pytest.approx(4.0 * got[0])

    def test_resistance_rises_with_temperature(self) -> None:
        cool, hot = kernels.joule_heating(
            np.full(2, 600.0), np.array([20.0, 100.0]),
            resistance_ohm_per_m_at_20c=7.0e-5,
            temperature_coefficient=0.004,
        )
        assert hot > cool

    def test_more_current_means_a_hotter_conductor(self) -> None:
        assert _conductor_temp(current=900.0) > _conductor_temp(current=300.0)

    def test_more_sun_means_a_hotter_conductor(self) -> None:
        assert _conductor_temp(radiation=1200.0) > _conductor_temp(radiation=100.0)

    def test_radiation_floors_the_cooling_in_dead_calm(self) -> None:
        """Radiation cannot be dropped: dead calm is the critical regime."""
        radiative = kernels.radiative_cooling(
            np.array([100.0]), np.array([35.0]), np.array([0.028]),
            emissivity=0.5,
        )
        assert radiative[0] > 0.0

    def test_convection_takes_the_max_not_the_sum(self) -> None:
        """IEEE 738 convention: the stronger mechanism governs.

        At very low wind the natural term dominates, so a small change in
        wind speed below that crossover changes nothing.
        """
        got = kernels.convective_cooling(
            np.full(2, 80.0), np.full(2, 35.0), np.array([0.0, 0.1]),
            np.ones(2), np.full(2, 0.028),
            natural_coefficient=3.6, forced_coefficient=2.1,
            forced_exponent=0.6,
        )
        assert got[0] == pytest.approx(got[1])


@pytest.mark.unit
class TestExceedanceWindowSpinUp:
    """No trailing-window blind spot in the exceedance counter.

    A plain 30-day count is NaN for 29 days, reads as zero exceedances in
    the composite, and makes the index STEP UP the day the window first
    fills - an artifact of how much record precedes a day rather than of
    that day's weather.
    """

    def test_exceedance_days_are_defined_from_the_first_day(self) -> None:
        out = ThermalSagHazardPipeline().run(
            _met(150, t_max=36.0, wind=0.8), _support(),
        ).sort_values("date")
        assert out["sag_exceedance_days_30d"].notna().all()

    def test_the_count_ramps_over_the_first_window_instead_of_stepping(
        self,
    ) -> None:
        out = ThermalSagHazardPipeline().run(
            _met(150, t_max=36.0, wind=0.8), _support(),
        ).sort_values("date")
        early = out["sag_exceedance_days_30d"].to_numpy()[:31]
        assert early[0] == 1.0
        assert np.all(np.diff(early[:30]) == 1.0)

    def test_the_index_has_no_discontinuity_where_the_window_fills(
        self,
    ) -> None:
        out = ThermalSagHazardPipeline().run(
            _met(150, t_max=36.0, wind=0.8), _support(),
        ).sort_values("date")
        jumps = np.abs(np.diff(out["thermal_sag_hazard_index"].to_numpy()))
        # 0.095 before the fix, at exactly day 29.
        assert jumps.max() < 0.02

    def test_steady_state_matches_the_plain_counter(self) -> None:
        """Only the spin-up changed; the full-window behaviour must not."""
        from hazard_platform.foundation.temporal.rolling import (
            rolling_exceedance_count,
        )
        rng = np.random.default_rng(3)
        sag = rng.random((3, 90)) * 1.5
        np.testing.assert_array_equal(
            kernels.sag_exceedance_days(sag, 30, 0.5)[..., 29:],
            rolling_exceedance_count(sag, window=30, threshold=0.5)[..., 29:],
        )


@pytest.mark.unit
class TestWindGoldBranch:
    def test_uses_sustained_speed_not_the_gust(self) -> None:
        """Here a gust would UNDER-predict, because wind is protective."""
        n = 90
        met = _met(n_days=n, wind=1.0)
        wind_gold = met[["h3_index_res9", "date"]].copy()
        wind_gold["wind_speed_terrain_adj_mps"] = 2.0
        wind_gold["wind_speed_gust_mps"] = 12.0

        gold = ThermalSagHazardPipeline().run(
            met, _support(), wind_gold_df=wind_gold,
        )
        assert gold["wind_speed_mps"].max() == pytest.approx(2.0)
        # The gust would have cooled the conductor far more, understating
        # the hazard rather than overstating it.
        sustained = _conductor_temp(wind=2.0)
        gusty = _conductor_temp(wind=12.0)
        assert sustained > gusty + 10.0

    def test_falls_back_to_met_wind_when_no_gold(self) -> None:
        gold = ThermalSagHazardPipeline().run(
            _met(n_days=60, wind=1.5), _support(),
        )
        assert gold["wind_speed_mps"].max() == pytest.approx(1.5)

    def test_cells_without_wind_gold_keep_the_met_fallback(self) -> None:
        other = "89283082805ffff"
        n = 90
        met = pd.concat([
            _met(n_days=n, wind=1.0),
            _met(n_days=n, wind=1.0, cell=other),
        ], ignore_index=True)
        support = pd.concat([_support(), _support(cell=other)], ignore_index=True)
        wind_gold = met[met["h3_index_res9"] == CELL][
            ["h3_index_res9", "date"]
        ].copy()
        wind_gold["wind_speed_terrain_adj_mps"] = 6.0

        gold = ThermalSagHazardPipeline().run(
            met, support, wind_gold_df=wind_gold,
        )
        assert gold[gold["h3_index_res9"] == CELL][
            "wind_speed_mps"
        ].max() == pytest.approx(6.0)
        assert gold[gold["h3_index_res9"] == other][
            "wind_speed_mps"
        ].max() == pytest.approx(1.0)

    def test_gold_without_a_speed_column_falls_back(self) -> None:
        met = _met(n_days=60, wind=2.5)
        wind_gold = met[["h3_index_res9", "date"]].copy()
        wind_gold["something_else"] = 1.0
        gold = ThermalSagHazardPipeline().run(
            met, _support(), wind_gold_df=wind_gold,
        )
        assert gold["wind_speed_mps"].max() == pytest.approx(2.5)


@pytest.mark.unit
class TestConfigValidation:
    @pytest.mark.parametrize(
        ("fn", "args", "kwargs", "match"),
        [
            (kernels.wind_direction_factor, (np.zeros(3), np.zeros(3)),
             {"parallel_floor": 1.5}, "parallel_floor"),
            (kernels.radiative_cooling,
             (np.full(3, 80.0), np.full(3, 20.0), np.full(3, 0.028)),
             {"emissivity": 0.0}, "emissivity"),
            (kernels.solar_heat_gain, (np.full(3, 900.0), np.full(3, 0.028)),
             {"absorptivity": 1.5}, "absorptivity"),
            (kernels.clearance_violation_risk, (np.zeros(3),),
             {"scale_m": 0.0}, "scale_m"),
            (kernels.sag_from_temperature,
             (np.full(3, 250.0), np.full(3, 1e-3)),
             {"reference_sag_fraction": 0.0}, "reference_sag_fraction"),
        ],
    )
    def test_invalid_parameters_raise(self, fn, args, kwargs, match) -> None:
        with pytest.raises(ValueError, match=match):
            fn(*args, **kwargs)

    def test_solver_rejects_bad_relaxation(self) -> None:
        with pytest.raises(ValueError, match="relaxation"):
            kernels.conductor_temperature(
                np.array([30.0]), np.array([1.0]), np.ones(1),
                np.array([900.0]), np.array([600.0]), np.array([0.028]),
                **{**BALANCE, "relaxation": 0.0},
            )

    def test_execution_panel_size_is_floored_at_one(self) -> None:
        config = ThermalSagHazardModelConfig()
        config.execution.max_cells_per_panel = 0
        gold = ThermalSagHazardPipeline(config).run(_met(n_days=90), _support())
        assert len(gold) == 90
