"""Physics and contract tests for the Wet-Dry Cycling hazard model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.hazards.wet_dry import kernels
from hazard_platform.hazards.wet_dry.config import WetDryHazardModelConfig
from hazard_platform.hazards.wet_dry.pipeline import WetDryHazardPipeline
from hazard_platform.hazards.wet_dry.schemas import HAZARD_DAILY_WET_DRY

CELL = "89283082803ffff"


def _met(
    n_days: int = 365,
    *,
    cell: str = CELL,
    t_mean: float | np.ndarray = 16.0,
    diurnal: float = 12.0,
    precip: float | np.ndarray = 3.0,
    rh: float | np.ndarray = 65.0,
    wind: float = 3.0,
    radiation: float = 200.0,
    start: str = "2024-01-01",
) -> pd.DataFrame:
    dates = pd.date_range(start, periods=n_days, freq="D")
    tm = (np.full(n_days, t_mean, dtype=np.float64)
          if np.isscalar(t_mean) else np.asarray(t_mean, dtype=np.float64))
    pr = (np.full(n_days, precip, dtype=np.float64)
          if np.isscalar(precip) else np.asarray(precip, dtype=np.float64))
    return pd.DataFrame({
        "h3_index_res9": cell,
        "date": dates,
        "temperature_min_c": tm - diurnal / 2,
        "temperature_max_c": tm + diurnal / 2,
        "precipitation_mm": pr,
        "relative_humidity_pct": (
            np.full(n_days, rh, dtype=np.float64)
            if np.isscalar(rh) else np.asarray(rh, dtype=np.float64)
        ),
        "wind_speed_mps": np.full(n_days, wind),
        "radiation_wm2": np.full(n_days, radiation),
    })


def _support(
    *,
    cell: str = CELL,
    clay_fraction: float = 0.40,
    awc_mm: float = 150.0,
    canopy_fraction: float = 0.3,
) -> pd.DataFrame:
    return pd.DataFrame([{
        "h3_index_res9": cell,
        "grid_cell_id": "cell-0",
        "h3_res7": "res7",
        "h3_res8": "res8",
        "centroid_lat": 38.5,
        "centroid_lon": -121.5,
        "clay_fraction": clay_fraction,
        "awc_mm": awc_mm,
        "canopy_fraction": canopy_fraction,
        "ra_mj_m2_day": 22.0,
    }])


def _spell_precip(
    n_days: int, *, spell_days: int = 30, wet_mm: float = 9.0,
) -> np.ndarray:
    """Alternating wet and dry spells, so the soil genuinely cycles.

    Constant precipitation - even with a seasonal temperature cycle -
    holds the store in a narrow band and produces *no* completed
    half-cycles at all. Every test that asserts something about cycling
    needs forcing that actually swings.
    """
    return np.where((np.arange(n_days) // spell_days) % 2 == 0, wet_mm, 0.0)


def _spell_rh(n_days: int, *, spell_days: int = 30) -> np.ndarray:
    """Surface humidity in step with the precipitation spells."""
    return np.where(
        (np.arange(n_days) // spell_days) % 2 == 0, 92.0, 45.0,
    )


@pytest.mark.unit
class TestSchemaAndContract:
    def test_output_matches_registered_schema_exactly(self) -> None:
        gold = WetDryHazardPipeline().run(_met(), _support())
        assert list(gold.columns) == [f.name for f in HAZARD_DAILY_WET_DRY.fields]

    def test_row_count_matches_input(self) -> None:
        gold = WetDryHazardPipeline().run(_met(n_days=120), _support())
        assert len(gold) == 120

    def test_empty_input_returns_empty_frame(self) -> None:
        assert WetDryHazardPipeline().run(_met().iloc[:0], _support()).empty

    def test_cell_without_support_is_skipped(self) -> None:
        gold = WetDryHazardPipeline().run(
            _met(), _support(cell="89283082807ffff"),
        )
        assert gold.empty

    def test_index_is_bounded(self) -> None:
        gold = WetDryHazardPipeline().run(_met(), _support())
        assert gold["wet_dry_hazard_index"].between(0.0, 1.0).all()


@pytest.mark.unit
class TestAmplitudeNotCount:
    """The model's distinguishing claim, asserted directly."""

    @staticmethod
    def _accumulate(series: np.ndarray, *, deadband: float = 0.05) -> tuple[int, float]:
        """Run the detector + damage accounting over one saturation series."""
        tp = np.array([series[0]])
        extreme = np.array([series[0]])
        direction = np.zeros(1)
        count, damage = 0, 0.0
        for value in series:
            step = kernels.turning_point_step(
                np.array([value]),
                last_turning_point=tp,
                running_extreme=extreme,
                direction=direction,
                deadband=deadband,
            )
            tp = step["last_turning_point"]
            extreme = step["running_extreme"]
            direction = step["direction"]
            half_range = step["half_cycle_range"][0]
            if half_range > 0.0:
                count += 1
                strain = kernels.swell_strain(
                    np.array([half_range]), np.array([0.8]),
                    strain_per_unit_saturation=0.06,
                )
                damage += kernels.cycle_damage_increment(
                    strain, strain_reference=0.02, exponent=2.5,
                )[0]
        return count, damage

    def test_equal_counts_can_differ_enormously_in_damage(self) -> None:
        """A binary cycle counter scores these two series identically.

        This is the whole argument for the model: the number of reversals
        is the same, the work done on the soil is not.
        """
        large = np.tile([0.15, 0.90], 40)
        small = np.tile([0.60, 0.72], 40)
        n_large, d_large = self._accumulate(large)
        n_small, d_small = self._accumulate(small)
        assert n_large == n_small, "the counts must match for the point to stand"
        assert d_large > 50 * d_small

    def test_damage_is_superlinear_in_amplitude(self) -> None:
        """Doubling the swing more than doubles the damage."""
        strain_single = kernels.swell_strain(
            np.array([0.2]), np.array([1.0]), strain_per_unit_saturation=0.06,
        )
        strain_double = kernels.swell_strain(
            np.array([0.4]), np.array([1.0]), strain_per_unit_saturation=0.06,
        )
        d1 = kernels.cycle_damage_increment(
            strain_single, strain_reference=0.02, exponent=2.5,
        )[0]
        d2 = kernels.cycle_damage_increment(
            strain_double, strain_reference=0.02, exponent=2.5,
        )[0]
        assert d2 > 4.0 * d1

    def test_exponent_one_collapses_toward_a_count(self) -> None:
        """At m=1 damage is linear in amplitude, the baseline behaviour."""
        strains = kernels.swell_strain(
            np.array([0.2, 0.4]), np.array([1.0, 1.0]),
            strain_per_unit_saturation=0.06,
        )
        d = kernels.cycle_damage_increment(
            strains, strain_reference=0.02, exponent=1.0,
        )
        assert d[1] == pytest.approx(2.0 * d[0])

    def test_pipeline_ranks_a_swinging_cell_above_a_steady_one(self) -> None:
        """Same total water, delivered steadily versus in bursts."""
        n = 365
        steady = _met(n_days=n, t_mean=16.0, precip=3.0)
        # Same total water: a month's worth delivered over 15 days then
        # nothing, versus the same amount spread evenly.
        bursty_precip = _spell_precip(n, spell_days=15, wet_mm=6.0)
        bursty = _met(n_days=n, t_mean=16.0, precip=bursty_precip)
        assert bursty_precip.sum() == pytest.approx(
            steady["precipitation_mm"].sum(), rel=0.10,
        )
        steady_gold = WetDryHazardPipeline().run(steady, _support())
        bursty_gold = WetDryHazardPipeline().run(bursty, _support())
        assert (
            bursty_gold["cumulative_cycle_damage"].max()
            > steady_gold["cumulative_cycle_damage"].max()
        )


@pytest.mark.unit
class TestTurningPointDetector:
    def test_deadband_suppresses_jitter(self) -> None:
        """Noise below the deadband must not manufacture cycles."""
        jitter = 0.5 + 0.01 * np.sin(np.arange(300))
        count, _ = TestAmplitudeNotCount._accumulate(jitter, deadband=0.05)
        assert count == 0

    def test_a_real_swing_is_detected(self) -> None:
        """Three legs complete exactly one half-cycle.

        The final descent has not reversed yet, so its half-cycle is still
        open - counting it would be counting a swing that has not happened.
        """
        series = np.concatenate([
            np.full(20, 0.2), np.full(20, 0.8), np.full(20, 0.2),
        ])
        count, _ = TestAmplitudeNotCount._accumulate(series, deadband=0.05)
        assert count == 1

    def test_gradual_cycling_is_detected(self) -> None:
        """Two half-cycles per period on a smooth series.

        A detector that only compared consecutive samples would report
        zero here: no single day moves more than the deadband.
        """
        series = 0.5 + 0.3 * np.sin(np.linspace(0.0, 8 * np.pi, 400))
        count, _ = TestAmplitudeNotCount._accumulate(series, deadband=0.05)
        assert count == 8

    def test_half_cycle_range_measures_the_actual_swing(self) -> None:
        series = np.concatenate([np.full(5, 0.2), np.full(5, 0.9), np.full(5, 0.2)])
        tp = np.array([series[0]])
        extreme = np.array([series[0]])
        direction = np.zeros(1)
        ranges = []
        for value in series:
            step = kernels.turning_point_step(
                np.array([value]), last_turning_point=tp,
                running_extreme=extreme, direction=direction, deadband=0.05,
            )
            tp, extreme, direction = (
                step["last_turning_point"], step["running_extreme"],
                step["direction"],
            )
            if step["half_cycle_range"][0] > 0.0:
                ranges.append(step["half_cycle_range"][0])
        assert ranges
        assert max(ranges) == pytest.approx(0.7, abs=0.01)

    def test_invalid_deadband_raises(self) -> None:
        with pytest.raises(ValueError, match="deadband"):
            kernels.turning_point_step(
                np.array([0.5]), last_turning_point=np.array([0.5]),
                running_extreme=np.array([0.5]), direction=np.zeros(1),
                deadband=0.0,
            )


@pytest.mark.unit
class TestSusceptibilityGate:
    def test_a_non_expansive_soil_accumulates_no_damage(self) -> None:
        """Sand cycles just as often and moves nothing."""
        n = 365
        met = _met(n_days=n, t_mean=18.0, precip=_spell_precip(n))
        sandy = WetDryHazardPipeline().run(met, _support(clay_fraction=0.05))
        assert sandy["shrink_swell_susceptibility"].max() == pytest.approx(0.0)
        assert sandy["cumulative_cycle_damage"].max() == pytest.approx(0.0)
        assert sandy["desiccation_crack_depth"].max() == pytest.approx(0.0)

    def test_clayey_soil_accumulates_more_than_a_marginal_one(self) -> None:
        n = 365
        met = _met(n_days=n, t_mean=18.0, precip=_spell_precip(n))
        marginal = WetDryHazardPipeline().run(met, _support(clay_fraction=0.25))
        clayey = WetDryHazardPipeline().run(met, _support(clay_fraction=0.55))
        assert (
            clayey["cumulative_cycle_damage"].max()
            > marginal["cumulative_cycle_damage"].max()
        )

    def test_a_deeper_store_damps_the_swing(self) -> None:
        n = 365
        met = _met(n_days=n, t_mean=18.0, precip=_spell_precip(n))
        shallow = WetDryHazardPipeline().run(met, _support(awc_mm=60.0))
        deep = WetDryHazardPipeline().run(met, _support(awc_mm=240.0))
        assert (
            shallow["moisture_cycle_amplitude"].max()
            >= deep["moisture_cycle_amplitude"].max()
        )


@pytest.mark.unit
class TestDesiccationCracking:
    def test_opens_when_dry_and_closes_when_wet(self) -> None:
        """The recovery term has to actually act, not merely exist."""
        depth = np.zeros(1)
        for _ in range(200):
            depth = kernels.desiccation_crack_step(
                depth, saturation=np.array([0.0]),
                susceptibility=np.array([1.0]),
                crack_threshold=0.35, open_rate=0.012, close_rate=0.06,
                max_depth=1.0,
            )
        assert depth[0] == pytest.approx(1.0)

        for _ in range(200):
            depth = kernels.desiccation_crack_step(
                depth, saturation=np.array([0.85]),
                susceptibility=np.array([1.0]),
                crack_threshold=0.35, open_rate=0.012, close_rate=0.06,
                max_depth=1.0,
            )
        assert depth[0] == pytest.approx(0.0)

    def test_opening_takes_longer_than_closing_at_full_drive(self) -> None:
        """A mature crack network is seasons of drying, not days.

        Opening fast enough to cap out in one dry season leaves the state
        pinned at its maximum, after which it carries no information and
        the infiltration feedback stops discriminating between cells.
        """
        def _steps_to(target: float, saturation: float, start: float) -> int:
            depth = np.array([start])
            for i in range(2000):
                depth = kernels.desiccation_crack_step(
                    depth, saturation=np.array([saturation]),
                    susceptibility=np.array([1.0]),
                    crack_threshold=0.35, open_rate=0.012, close_rate=0.06,
                    max_depth=1.0,
                )
                if (target == 1.0 and depth[0] >= 1.0) or (
                    target == 0.0 and depth[0] <= 0.0
                ):
                    return i + 1
            return 2000

        assert _steps_to(1.0, 0.0, 0.0) > _steps_to(0.0, 1.0, 1.0)

    def test_non_expansive_soil_never_cracks(self) -> None:
        depth = np.zeros(1)
        for _ in range(500):
            depth = kernels.desiccation_crack_step(
                depth, saturation=np.array([0.0]),
                susceptibility=np.array([0.0]),
                crack_threshold=0.35, open_rate=0.012, close_rate=0.06,
                max_depth=1.0,
            )
        assert depth[0] == 0.0

    def test_cracks_raise_infiltration_capacity(self) -> None:
        """The feedback: cracked soil admits the next storm faster."""
        base = np.array([35.0, 35.0])
        got = kernels.crack_enhanced_infiltration(
            base, np.array([0.0, 1.0]), max_enhancement=2.0,
        )
        assert got[0] == pytest.approx(35.0)
        assert got[1] == pytest.approx(105.0)

    def test_feedback_shows_up_in_the_pipeline(self) -> None:
        n = 500
        met = _met(n_days=n, t_mean=22.0, precip=_spell_precip(n, spell_days=45))
        gold = WetDryHazardPipeline().run(met, _support(clay_fraction=0.55))
        capacity = gold["crack_enhanced_infiltration_mm_day"]
        # Starts at the uncracked base and rises as cracking accumulates.
        assert capacity.iloc[0] == pytest.approx(35.0, abs=0.1)
        assert capacity.max() > 35.0


@pytest.mark.unit
class TestMaterialTerm:
    def test_zero_surface_cycles_means_no_material_damage(self) -> None:
        got = kernels.material_cycling_damage(
            np.zeros(3), np.full(3, 0.8), np.full(3, 0.8),
            cycle_reference=30.0, severity_weight=0.6,
        )
        assert np.all(got == 0.0)

    def test_harsher_swings_score_higher_at_equal_counts(self) -> None:
        """Damp-throughout cycling is gentler than saturated-to-bone-dry."""
        cycles = np.full(2, 20.0)
        gentle, harsh = kernels.material_cycling_damage(
            cycles, np.array([0.2, 0.9]), np.array([0.2, 0.9]),
            cycle_reference=30.0, severity_weight=0.6,
        )
        assert harsh > gentle

    def test_is_independent_of_the_soil_susceptibility(self) -> None:
        """A coating on a pole in sand still cycles."""
        n = 365
        met = _met(
            n_days=n, t_mean=18.0,
            precip=_spell_precip(n), rh=_spell_rh(n),
        )
        sandy = WetDryHazardPipeline().run(met, _support(clay_fraction=0.05))
        assert sandy["material_cycling_damage"].max() > 0.0


@pytest.mark.unit
class TestSoilWaterRecovery:
    def test_local_store_recovers_during_a_dry_spell(self) -> None:
        """state_runner uses the local branch, so it is the production path.

        A store that only ever filled would stop cycling entirely, which
        for this model means no signal at all rather than a biased one.
        """
        n = 300
        precip = np.zeros(n)
        precip[:30] = 25.0
        gold = WetDryHazardPipeline().run(
            _met(n_days=n, t_mean=18.0, precip=precip), _support(),
        )
        sat = gold["soil_saturation"].to_numpy()
        assert sat[:40].max() > 0.5
        assert sat[-1] < sat[:40].max() / 2


@pytest.mark.unit
class TestHydrologyBranch:
    def test_upstream_saturation_is_used_when_supplied(self) -> None:
        n = 200
        met = _met(n_days=n, t_mean=18.0, precip=0.0)
        hydro = met[["h3_index_res9", "date"]].copy()
        # An externally supplied series that swings hard.
        hydro["saturation_ratio"] = np.where(np.arange(n) % 60 < 30, 0.9, 0.1)
        local = WetDryHazardPipeline().run(met, _support())
        upstream = WetDryHazardPipeline().run(met, _support(), hydrology_df=hydro)
        assert (
            upstream["half_cycle_count"].max() > local["half_cycle_count"].max()
        )

    def test_cells_without_upstream_rows_keep_the_local_branch(self) -> None:
        other = "89283082805ffff"
        n = 150
        met = pd.concat([
            _met(n_days=n, t_mean=18.0),
            _met(n_days=n, t_mean=18.0, cell=other),
        ], ignore_index=True)
        support = pd.concat([_support(), _support(cell=other)], ignore_index=True)
        hydro = met[met["h3_index_res9"] == CELL][
            ["h3_index_res9", "date"]
        ].copy()
        hydro["saturation_ratio"] = 0.95

        mixed = WetDryHazardPipeline().run(met, support, hydrology_df=hydro)
        plain = WetDryHazardPipeline().run(met, support)
        for frame in (mixed, plain):
            frame.sort_values(["h3_index_res9", "date"], inplace=True)
        np.testing.assert_allclose(
            mixed[mixed["h3_index_res9"] == other]["soil_saturation"].to_numpy(),
            plain[plain["h3_index_res9"] == other]["soil_saturation"].to_numpy(),
        )


@pytest.mark.unit
class TestConfigValidation:
    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"strain_reference": 0.0, "exponent": 2.5}, "strain_reference"),
            ({"strain_reference": 0.02, "exponent": 0.0}, "exponent"),
        ],
    )
    def test_invalid_damage_parameters_raise(self, kwargs, match) -> None:
        with pytest.raises(ValueError, match=match):
            kernels.cycle_damage_increment(np.full(3, 0.01), **kwargs)

    def test_crack_threshold_must_be_interior(self) -> None:
        with pytest.raises(ValueError, match="crack_threshold"):
            kernels.desiccation_crack_step(
                np.zeros(1), saturation=np.array([0.5]),
                susceptibility=np.array([1.0]), crack_threshold=1.0,
                open_rate=0.01, close_rate=0.06, max_depth=1.0,
            )

    def test_execution_panel_size_is_floored_at_one(self) -> None:
        config = WetDryHazardModelConfig()
        config.execution.max_cells_per_panel = 0
        gold = WetDryHazardPipeline(config).run(_met(n_days=90), _support())
        assert len(gold) == 90
