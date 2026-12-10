"""Physics and contract tests for the Wind-Induced Fatigue Support model."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from hazard_platform.hazards.wind_fatigue import kernels
from hazard_platform.hazards.wind_fatigue.config import WindFatigueHazardModelConfig
from hazard_platform.hazards.wind_fatigue.pipeline import WindFatigueHazardPipeline
from hazard_platform.hazards.wind_fatigue.schemas import HAZARD_DAILY_WIND_FATIGUE

CELL = "89283082803ffff"

# Smooth fetch: the dangerous terrain for aeolian vibration.
OPEN_WATER_Z0 = 0.0002
FOREST_Z0 = 1.0


def _met(
    n_days: int = 365,
    *,
    cell: str = CELL,
    wind: float | np.ndarray = 5.0,
    t_mean: float | np.ndarray = 10.0,
    diurnal: float = 10.0,
    start: str = "2024-01-01",
) -> pd.DataFrame:
    dates = pd.date_range(start, periods=n_days, freq="D")

    def _arr(value: float | np.ndarray) -> np.ndarray:
        return (np.full(n_days, value, dtype=np.float64)
                if np.isscalar(value) else np.asarray(value, dtype=np.float64))

    tm = _arr(t_mean)
    return pd.DataFrame({
        "h3_index_res9": cell,
        "date": dates,
        "temperature_min_c": tm - diurnal / 2,
        "temperature_max_c": tm + diurnal / 2,
        "wind_speed_mps": _arr(wind),
    })


def _support(
    *,
    cell: str = CELL,
    z0_m: float = OPEN_WATER_Z0,
    conductor_diameter_m: float = 0.028,
    damping_index: float = 0.2,
) -> pd.DataFrame:
    return pd.DataFrame([{
        "h3_index_res9": cell,
        "grid_cell_id": "cell-0",
        "h3_res7": "res7",
        "h3_res8": "res8",
        "centroid_lat": 42.0,
        "centroid_lon": -72.0,
        "z0_m": z0_m,
        "conductor_diameter_m": conductor_diameter_m,
        "damping_index": damping_index,
    }])


def _damage(**kwargs) -> float:
    """Two-year accumulated damage for one constant-forcing case."""
    n = 730
    met = _met(n_days=n, wind=kwargs.pop("wind", 5.0),
               t_mean=kwargs.pop("t_mean", 10.0))
    gold = WindFatigueHazardPipeline().run(met, _support(**kwargs))
    return float(gold["cumulative_fatigue_damage"].max())


@pytest.mark.unit
class TestSchemaAndContract:
    def test_output_matches_registered_schema_exactly(self) -> None:
        gold = WindFatigueHazardPipeline().run(_met(), _support())
        assert list(gold.columns) == [
            f.name for f in HAZARD_DAILY_WIND_FATIGUE.fields
        ]

    def test_row_count_matches_input(self) -> None:
        gold = WindFatigueHazardPipeline().run(_met(n_days=120), _support())
        assert len(gold) == 120

    def test_empty_input_returns_empty_frame(self) -> None:
        assert WindFatigueHazardPipeline().run(_met().iloc[:0], _support()).empty

    def test_cell_without_support_is_skipped(self) -> None:
        gold = WindFatigueHazardPipeline().run(
            _met(), _support(cell="89283082807ffff"),
        )
        assert gold.empty

    def test_index_is_bounded(self) -> None:
        gold = WindFatigueHazardPipeline().run(_met(), _support())
        assert gold["wind_fatigue_hazard_index"].between(0.0, 1.0).all()


@pytest.mark.unit
class TestTheWindInversion:
    """A gale is harmless; a steady breeze is what breaks strands."""

    def test_excitation_window_closes_above_the_band(self) -> None:
        got = kernels.aeolian_wind_window(
            np.array([3.0, 7.0, 12.0, 20.0, 30.0]),
            low_mps=1.0, high_mps=7.0, edge_sigma_mps=1.5,
        )
        assert got[0] == pytest.approx(1.0)
        assert got[1] == pytest.approx(1.0)
        assert got[2] < 0.05
        assert got[3] == pytest.approx(0.0, abs=1e-9)
        assert got[4] == pytest.approx(0.0, abs=1e-9)

    def test_a_gale_accumulates_no_damage_at_all(self) -> None:
        """The headline claim, end to end.

        The Wind hazard's own ``fatigue_damage`` is monotone in dynamic
        pressure and would rank this the worst case. Here it is exactly
        zero.
        """
        assert _damage(wind=25.0) == pytest.approx(0.0)
        assert _damage(wind=40.0) == pytest.approx(0.0)

    def test_damage_peaks_inside_the_band_not_above_it(self) -> None:
        by_speed = {u: _damage(wind=float(u)) for u in (3, 5, 7, 9, 12, 25)}
        peak = max(by_speed, key=by_speed.__getitem__)
        assert peak == 7
        assert by_speed[7] > by_speed[5] > 0.0
        assert by_speed[12] == pytest.approx(0.0)
        assert by_speed[25] == pytest.approx(0.0)

    def test_wind_below_the_band_is_harmless(self) -> None:
        """Below the excitation band there is no coherent shedding.

        THIS USED TO PROBE 2.0 m/s and assert the same thing, which was
        true only because the strain scale was 2.70x too low. 2 m/s is
        INSIDE the model's own declared 1-7 m/s band - ``aeolian_wind_
        window(2.0)`` is 1.0 - so asserting it is harmless contradicted
        the band definition, and a steady low wind on a badly damped span
        is the classic damaging aeolian condition rather than a benign one.
        With the Poffenberger-Swart scale derived rather than chosen,
        2 m/s reaches 169.7 microstrain against a 150 endurance limit on
        every day of the fixture.

        So the claim is now made where it is actually true, and for the
        right reason. The shedding FREQUENCY scales with wind speed, so at
        0.2 m/s it is 1.3 Hz and the strain the span could reach even at
        its amplitude cap is far below the endurance limit. It is the
        frequency that makes a very light wind harmless here, NOT a closed
        excitation window: measured, the window is still 0.867 at 0.2 m/s
        because the band's low edge is soft - ``low_mps`` 1.0 against an
        ``edge_sigma_mps`` of 1.5 - which is worth knowing and is a
        separate question from this one.
        """
        gold = WindFatigueHazardPipeline().run(
            _met(n_days=365, wind=0.2), _support(),
        )
        assert gold["vortex_shedding_frequency_hz"].max() < 2.0
        assert not gold["above_endurance_limit"].any()
        assert gold["cumulative_fatigue_damage"].max() == pytest.approx(0.0)


@pytest.mark.unit
class TestTheTerrainInversion:
    """Rough terrain protects, which is backwards from Wind Loading."""

    def test_turbulence_intensity_rises_with_roughness(self) -> None:
        got = kernels.turbulence_intensity(
            np.array([OPEN_WATER_Z0, 0.03, 0.25, FOREST_Z0]),
            height_m=10.0, floor=0.05, ceiling=0.45,
        )
        assert got[0] < got[1] < got[2] < got[3]

    def test_suppression_falls_with_turbulence(self) -> None:
        ti = kernels.turbulence_intensity(
            np.array([OPEN_WATER_Z0, FOREST_Z0]),
            height_m=10.0, floor=0.05, ceiling=0.45,
        )
        got = kernels.turbulence_suppression(
            ti, reference_ti=0.15, exponent=3.0,
        )
        assert got[0] > 0.5
        assert got[1] < 0.1

    def test_forest_accumulates_far_less_than_open_water(self) -> None:
        """Identical wind, opposite terrain: the protective inversion."""
        smooth = _damage(wind=6.0, z0_m=OPEN_WATER_Z0)
        rough = _damage(wind=6.0, z0_m=FOREST_Z0)
        assert smooth > 0.0
        assert rough < smooth / 100.0

    def test_monotone_decreasing_in_roughness(self) -> None:
        values = [
            _damage(wind=6.0, z0_m=z) for z in (OPEN_WATER_Z0, 0.03, 0.25, 1.0)
        ]
        assert values == sorted(values, reverse=True)


@pytest.mark.unit
class TestEnduranceLimit:
    """Without it, 10^6 cycles a day drives everything to failure."""

    def test_below_the_limit_is_exactly_zero(self) -> None:
        got = kernels.endurance_limited_damage(
            np.array([50.0, 120.0, 150.0]), np.full(3, 2.0e6),
            endurance_limit_microstrain=150.0,
            cycles_to_failure_at_reference=5.0e9,
            reference_strain_microstrain=200.0,
            slope_exponent=5.0,
        )
        assert np.all(got == 0.0)

    def test_a_million_cycles_below_the_limit_still_does_nothing(self) -> None:
        got = kernels.endurance_limited_damage(
            np.array([149.0]), np.array([1.0e12]),
            endurance_limit_microstrain=150.0,
            cycles_to_failure_at_reference=5.0e9,
            reference_strain_microstrain=200.0,
            slope_exponent=5.0,
        )
        assert got[0] == 0.0

    def test_above_the_limit_is_steeply_superlinear(self) -> None:
        low, high = kernels.endurance_limited_damage(
            np.array([160.0, 320.0]), np.full(2, 2.0e6),
            endurance_limit_microstrain=150.0,
            cycles_to_failure_at_reference=5.0e9,
            reference_strain_microstrain=200.0,
            slope_exponent=5.0,
        )
        # Doubling the strain raises damage by ~2^5.
        assert high > 25.0 * low

    def test_cycles_per_day_is_the_order_of_a_million(self) -> None:
        """The magnitude that makes the limit non-optional."""
        got = kernels.cycles_per_day(np.array([20.0]), np.array([0.5]))
        assert got[0] == pytest.approx(864_000.0)

    def test_exceedance_days_are_tracked(self) -> None:
        gold = WindFatigueHazardPipeline().run(
            _met(n_days=120, wind=7.0), _support(),
        )
        assert gold["above_endurance_limit"].all()
        assert gold["endurance_exceedance_days_30d"].max() == pytest.approx(30.0)


@pytest.mark.unit
class TestIrreversibility:
    """Fatigue does not recover - deliberately unlike every other hazard."""

    def test_accumulation_is_monotone(self) -> None:
        gold = WindFatigueHazardPipeline().run(
            _met(n_days=365, wind=7.0), _support(),
        )
        damage = gold["cumulative_fatigue_damage"].to_numpy()
        assert np.all(np.diff(damage) >= 0.0)

    def test_a_calm_spell_does_not_reduce_damage(self) -> None:
        """No recovery term, on purpose: metal does not un-fatigue.

        Every other state recursion in this platform needs a recovery term.
        This one must NOT have one, and a test that would have caught a
        spurious decay is worth keeping.
        """
        n = 400
        wind = np.where(np.arange(n) < 100, 7.0, 0.0)
        gold = WindFatigueHazardPipeline().run(
            _met(n_days=n, wind=wind), _support(),
        )
        damage = gold["cumulative_fatigue_damage"].to_numpy()
        peak_during = damage[99]
        assert peak_during > 0.0
        assert damage[-1] == pytest.approx(peak_during)

    def test_accumulate_damage_has_no_cap(self) -> None:
        """``D >= 1`` is a meaningful terminal state, not lost signal."""
        got = kernels.accumulate_damage(np.array([5.0]), np.array([3.0]))
        assert got[0] == pytest.approx(8.0)

    def test_remaining_life_floors_at_zero(self) -> None:
        got = kernels.remaining_life_fraction(np.array([0.0, 0.25, 1.0, 4.0]))
        assert got.tolist() == pytest.approx([1.0, 0.75, 0.0, 0.0])


@pytest.mark.unit
class TestConductorResponse:
    def test_shedding_frequency_follows_strouhal(self) -> None:
        got = kernels.vortex_shedding_frequency(
            np.array([3.0]), np.array([0.028]), strouhal=0.185,
        )
        assert got[0] == pytest.approx(0.185 * 3.0 / 0.028)

    def test_a_thinner_conductor_sheds_faster(self) -> None:
        thin, thick = kernels.vortex_shedding_frequency(
            np.full(2, 5.0), np.array([0.010, 0.040]), strouhal=0.185,
        )
        assert thin > thick

    def test_cooling_raises_the_tension_factor(self) -> None:
        cold, warm = kernels.tension_factor(
            np.array([-20.0, 35.0]),
            reference_temp_c=15.0, per_degree=0.01, max_factor=1.4,
        )
        assert cold > 1.0 > warm

    def test_cold_weather_accumulates_more_than_warm(self) -> None:
        """The classic aeolian condition is a cold calm night."""
        cold = _damage(wind=6.0, t_mean=-15.0)
        warm = _damage(wind=6.0, t_mean=30.0)
        assert cold > warm

    def test_damping_is_the_engineering_control(self) -> None:
        undamped = _damage(wind=7.0, damping_index=0.0)
        damped = _damage(wind=7.0, damping_index=0.8)
        assert undamped > 0.0
        assert damped < undamped / 10.0

    def test_steadiness_rewards_a_constant_wind(self) -> None:
        got = kernels.steadiness(
            np.array([0.0, 2.0, 10.0]), reference_std_mps=2.0,
        )
        assert got[0] == pytest.approx(1.0)
        assert got[1] == pytest.approx(0.5)
        assert got[2] < 0.2


@pytest.mark.unit
class TestWindGoldBranch:
    def test_uses_sustained_speed_not_the_gust(self) -> None:
        """Here a gust does not merely inflate - it leaves the band.

        The excitation window is a narrow 1-7 m/s band, so taking the gust
        column would report ZERO fatigue on exactly the days that cause it.
        """
        n = 120
        met = _met(n_days=n, wind=3.0)
        wind_gold = met[["h3_index_res9", "date"]].copy()
        wind_gold["wind_speed_terrain_adj_mps"] = 6.0
        wind_gold["wind_speed_gust_mps"] = 18.0

        gold = WindFatigueHazardPipeline().run(
            met, _support(), wind_gold_df=wind_gold,
        )
        assert gold["wind_speed_mps"].max() == pytest.approx(6.0)
        # In-band, so the window is open. Had the gust been used it would
        # have been shut.
        assert gold["aeolian_wind_window"].min() == pytest.approx(1.0)
        shut = kernels.aeolian_wind_window(
            np.array([18.0]), low_mps=1.0, high_mps=7.0, edge_sigma_mps=1.5,
        )[0]
        assert shut == pytest.approx(0.0, abs=1e-9)

    def test_falls_back_to_met_wind_when_no_gold(self) -> None:
        gold = WindFatigueHazardPipeline().run(
            _met(n_days=60, wind=5.5), _support(),
        )
        assert gold["wind_speed_mps"].max() == pytest.approx(5.5)

    def test_cells_without_wind_gold_keep_the_met_fallback(self) -> None:
        other = "89283082805ffff"
        n = 90
        met = pd.concat([
            _met(n_days=n, wind=4.0),
            _met(n_days=n, wind=4.0, cell=other),
        ], ignore_index=True)
        support = pd.concat([_support(), _support(cell=other)], ignore_index=True)
        wind_gold = met[met["h3_index_res9"] == CELL][
            ["h3_index_res9", "date"]
        ].copy()
        wind_gold["wind_speed_terrain_adj_mps"] = 6.5

        gold = WindFatigueHazardPipeline().run(
            met, support, wind_gold_df=wind_gold,
        )
        assert gold[gold["h3_index_res9"] == CELL][
            "wind_speed_mps"
        ].max() == pytest.approx(6.5)
        assert gold[gold["h3_index_res9"] == other][
            "wind_speed_mps"
        ].max() == pytest.approx(4.0)

    def test_gold_without_a_speed_column_falls_back(self) -> None:
        met = _met(n_days=60, wind=4.5)
        wind_gold = met[["h3_index_res9", "date"]].copy()
        wind_gold["something_else"] = 1.0
        gold = WindFatigueHazardPipeline().run(
            met, _support(), wind_gold_df=wind_gold,
        )
        assert gold["wind_speed_mps"].max() == pytest.approx(4.5)


@pytest.mark.unit
class TestConfigValidation:
    @pytest.mark.parametrize(
        ("fn", "args", "kwargs", "match"),
        [
            (kernels.turbulence_intensity, (np.full(3, 0.1),),
             {"height_m": 0.0, "floor": 0.05, "ceiling": 0.45}, "height_m"),
            (kernels.turbulence_intensity, (np.full(3, 0.1),),
             {"height_m": 10.0, "floor": 0.5, "ceiling": 0.2}, "floor"),
            (kernels.vortex_shedding_frequency,
             (np.full(3, 5.0), np.full(3, 0.028)),
             {"strouhal": 0.0}, "strouhal"),
            (kernels.aeolian_wind_window, (np.full(3, 5.0),),
             {"low_mps": 7.0, "high_mps": 1.0, "edge_sigma_mps": 1.5},
             "low_mps"),
        ],
    )
    def test_invalid_parameters_raise(self, fn, args, kwargs, match) -> None:
        with pytest.raises(ValueError, match=match):
            fn(*args, **kwargs)

    def test_endurance_limit_must_be_non_negative(self) -> None:
        with pytest.raises(ValueError, match="endurance_limit"):
            kernels.endurance_limited_damage(
                np.full(3, 200.0), np.full(3, 1e6),
                endurance_limit_microstrain=-1.0,
                cycles_to_failure_at_reference=5e9,
                reference_strain_microstrain=200.0,
                slope_exponent=5.0,
            )

    def test_execution_panel_size_is_floored_at_one(self) -> None:
        config = WindFatigueHazardModelConfig()
        config.execution.max_cells_per_panel = 0
        gold = WindFatigueHazardPipeline(config).run(_met(n_days=90), _support())
        assert len(gold) == 90


@pytest.mark.unit
class TestPoffenbergerSwartScale:
    """The strain coefficient, derived rather than hand-set.

    ``BendingStrainConfig.scale`` was a single 500.0 that the config itself
    called "the single most important number to calibrate" - a parameter
    with no independent measurement and no literature value, which is to
    say one nobody could check. It is now five conductor properties, each
    of which has one.
    """

    REFERENCE: ClassVar[dict[str, float]] = {
        "strand_diameter_m": 4.44e-3,
        "flexural_rigidity_nm2": 1600.0,
        "tension_n": 28000.0,
        "mass_per_length_kg_m": 1.628,
        "measurement_offset_m": 0.089,
    }

    def test_it_reproduces_the_hand_computed_value(self) -> None:
        """Checked against the formula evaluated by hand, not this code."""
        got = kernels.poffenberger_swart_scale(**self.REFERENCE)
        assert got == pytest.approx(1347.9, rel=1e-3)

    def test_the_shipped_config_uses_the_derived_value(self) -> None:
        from hazard_platform.hazards.wind_fatigue.config import (
            BendingStrainConfig,
        )

        assert BendingStrainConfig().scale == pytest.approx(1347.9, rel=1e-3)

    def test_it_is_2_7x_the_hand_set_constant_it_replaced(self) -> None:
        """The number that mattered: 500.0 put the strain at a quarter of
        the range aeolian fatigue occupies."""
        from hazard_platform.hazards.wind_fatigue.config import (
            BendingStrainConfig,
        )

        assert BendingStrainConfig().scale / 500.0 == pytest.approx(2.70, abs=0.02)

    def test_a_slacker_conductor_has_the_HIGHER_strain_coefficient(
        self,
    ) -> None:
        """Tension is the strongest lever AND it runs the way you would
        not guess, which is the reason to pin it in a test.

        Measured: 1842 at 14 kN, 1348 at 28 kN, 1000 at 56 kN - roughly
        ``T**-0.4``. I assumed the opposite when writing this test and the
        assertion failed. The mechanism is the mode shape: a slacker
        conductor has a slower wave speed, so at a given frequency the
        wavelength is shorter and the curvature at the clamp is sharper.
        """
        scales = [
            kernels.poffenberger_swart_scale(
                **{**self.REFERENCE, "tension_n": t},
            )
            for t in (14000.0, 28000.0, 56000.0)
        ]
        assert scales[0] > scales[1] > scales[2]
        assert scales[0] == pytest.approx(1841.6, rel=1e-3)
        assert scales[2] == pytest.approx(999.6, rel=1e-3)

    def test_the_full_denominator_is_used_not_its_asymptote(self) -> None:
        """``px`` is 0.37 for the reference conductor, so ``e^-px`` is 0.69
        and dropping it - the large-px simplification - would overstate the
        denominator about fourfold and understate the scale to match.
        """
        import math

        r = self.REFERENCE
        p = math.sqrt(r["tension_n"] / r["flexural_rigidity_nm2"])
        px = p * r["measurement_offset_m"]
        assert px < 1.0, "the asymptotic form would be valid, invalidating this test"
        full = 4.0 * (math.exp(-px) - 1.0 + px)
        asymptotic = 4.0 * px
        assert asymptotic / full > 3.0

    def test_degenerate_inputs_raise(self) -> None:
        for field in self.REFERENCE:
            with pytest.raises(ValueError, match=field):
                kernels.poffenberger_swart_scale(
                    **{**self.REFERENCE, field: 0.0},
                )

    def test_the_strain_reference_cancels_the_diameter(self) -> None:
        """The index normalises strain by the model's credible maximum -
        the amplitude cap at the top of the band - and the diameter drops
        out of it, so no new constant is introduced.
        """
        from hazard_platform.hazards.wind_fatigue.config import (
            WindFatigueHazardModelConfig,
        )

        cfg = WindFatigueHazardModelConfig()
        reference = (
            cfg.bending.scale * cfg.conductor.max_amplitude_ratio
            * cfg.conductor.strouhal * cfg.flow.high_mps
        )
        strain_at_cap = kernels.bending_strain_microstrain(
            np.array([cfg.conductor.max_amplitude_ratio]),
            np.array([cfg.conductor.strouhal * cfg.flow.high_mps
                      / cfg.conductor.default_diameter_m]),
            np.array([cfg.conductor.default_diameter_m]),
            scale=cfg.bending.scale,
        )
        assert strain_at_cap[0] == pytest.approx(reference, rel=1e-9)
        assert reference > cfg.damage.endurance_limit_microstrain, (
            "the reference must sit ABOVE the endurance limit or the strain "
            "term saturates on every damaging row, which is what using the "
            "limit itself as the reference did"
        )
