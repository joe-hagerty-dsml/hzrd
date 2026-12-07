"""Physics and contract tests for the Frost Heave Support hazard model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.hazards.frost_heave import kernels
from hazard_platform.hazards.frost_heave.config import FrostHeaveHazardModelConfig
from hazard_platform.hazards.frost_heave.pipeline import FrostHeaveHazardPipeline
from hazard_platform.hazards.frost_heave.schemas import HAZARD_DAILY_FROST_HEAVE

CELL = "89283082803ffff"


def _met(
    n_days: int = 180,
    *,
    cell: str = CELL,
    t_mean: float | np.ndarray = -6.0,
    diurnal: float = 8.0,
    precip: float | np.ndarray = 2.0,
    rh: float = 80.0,
    wind: float = 3.0,
    radiation: float = 100.0,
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
        "relative_humidity_pct": np.full(n_days, rh),
        "wind_speed_mps": np.full(n_days, wind),
        "radiation_wm2": np.full(n_days, radiation),
    })


def _support(
    *,
    cell: str = CELL,
    silt_fraction: float = 0.5,
    clay_fraction: float = 0.2,
    awc_mm: float = 150.0,
    slope_deg: float = 3.0,
    flow_accumulation: float = 40.0,
    drainage_limitation: float = 0.4,
) -> pd.DataFrame:
    return pd.DataFrame([{
        "h3_index_res9": cell,
        "grid_cell_id": "cell-0",
        "h3_res7": "res7",
        "h3_res8": "res8",
        "centroid_lat": 44.0,
        "centroid_lon": -71.4,
        "silt_fraction": silt_fraction,
        "clay_fraction": clay_fraction,
        "awc_mm": awc_mm,
        "slope_deg": slope_deg,
        "flow_accumulation": flow_accumulation,
        "z0_m": 0.1,
        "land_cover_modifier": 0.0,
        "drainage_limitation": drainage_limitation,
        "ra_mj_m2_day": 20.0,
    }])


@pytest.mark.unit
class TestSchemaAndContract:
    def test_output_matches_registered_schema_exactly(self) -> None:
        gold = FrostHeaveHazardPipeline().run(_met(), _support())
        assert list(gold.columns) == [f.name for f in HAZARD_DAILY_FROST_HEAVE.fields]

    def test_row_count_matches_input(self) -> None:
        gold = FrostHeaveHazardPipeline().run(_met(n_days=90), _support())
        assert len(gold) == 90

    def test_empty_input_returns_empty_frame(self) -> None:
        empty = _met().iloc[:0]
        assert FrostHeaveHazardPipeline().run(empty, _support()).empty

    def test_cell_without_support_is_skipped(self) -> None:
        gold = FrostHeaveHazardPipeline().run(
            _met(), _support(cell="89283082807ffff"),
        )
        assert gold.empty

    def test_index_is_bounded(self) -> None:
        gold = FrostHeaveHazardPipeline().run(_met(), _support())
        idx = gold["frost_heave_hazard_index"]
        assert idx.between(0.0, 1.0).all()


@pytest.mark.unit
class TestSegregationPotential:
    """The model's distinguishing physics: heave peaks at a moderate rate."""

    def test_peaks_at_the_configured_optimal_rate(self) -> None:
        rates = np.linspace(0.0, 40.0, 401)
        sp = kernels.segregation_potential(
            np.full_like(rates, 0.8), np.full_like(rates, 0.7), rates,
            optimal_rate_mm_day=8.0, rate_sigma_mm_day=6.0,
        )
        assert rates[int(np.argmax(sp))] == pytest.approx(8.0, abs=0.2)

    def test_a_very_fast_front_lenses_less_than_a_moderate_one(self) -> None:
        """Fast freezing traps pore water in place - it does not heave.

        This is the assertion that separates the model from a cold
        threshold. A naive formulation would have the 60 mm/day case as
        the worst.
        """
        fs, w = np.full(3, 0.8), np.full(3, 0.7)
        slow, moderate, fast = kernels.segregation_potential(
            fs, w, np.array([1.0, 8.0, 60.0]),
            optimal_rate_mm_day=8.0, rate_sigma_mm_day=6.0,
        )
        assert moderate > slow
        assert moderate > fast
        assert fast < slow

    def test_zero_susceptibility_or_water_means_no_lensing(self) -> None:
        """The triad is multiplicative: any missing leg zeroes the result."""
        rate = np.full(3, 8.0)
        no_soil = kernels.segregation_potential(
            np.zeros(3), np.full(3, 0.9), rate,
            optimal_rate_mm_day=8.0, rate_sigma_mm_day=6.0,
        )
        no_water = kernels.segregation_potential(
            np.full(3, 0.9), np.zeros(3), rate,
            optimal_rate_mm_day=8.0, rate_sigma_mm_day=6.0,
        )
        assert np.all(no_soil == 0.0)
        assert np.all(no_water == 0.0)

    def test_silt_outweighs_clay_in_susceptibility(self) -> None:
        """Casagrande ordering: silt lenses, clay is too impermeable."""
        silty = kernels.frost_susceptibility(
            silt_fraction=np.array([0.6]), clay_fraction=np.array([0.0]),
            silt_weight=0.85, clay_weight=0.30,
        )
        clayey = kernels.frost_susceptibility(
            silt_fraction=np.array([0.0]), clay_fraction=np.array([0.6]),
            silt_weight=0.85, clay_weight=0.30,
        )
        assert silty[0] > clayey[0]


@pytest.mark.unit
class TestFrostFront:
    def test_front_advances_only_while_freezing(self) -> None:
        """A warm day must not deepen the front, whatever the target says.

        The equilibrium depth comes from a trailing index and from snow
        damping, both of which can jump upward on a warm day - notably
        when a spring pack melts off. Without the freezing gate the front
        would chase that target down into thawing ground.
        """
        deep_target = np.array([2.0])
        warm = kernels.frost_depth_step(
            np.array([0.5]),
            equilibrium_depth_m=deep_target,
            freezing_degree_days=np.array([0.0]),
            thawing_degree_days=np.array([5.0]),
            advance_fraction=0.25,
            thaw_retreat_m_per_dd=0.02,
            max_depth_m=3.0,
        )
        assert warm[0] < 0.5

    def test_front_retreats_to_zero_over_a_thaw(self) -> None:
        """The recovery term: without it the profile never leaves winter."""
        depth = np.array([1.0])
        for _ in range(60):
            depth = kernels.frost_depth_step(
                depth,
                equilibrium_depth_m=np.array([0.0]),
                freezing_degree_days=np.array([0.0]),
                thawing_degree_days=np.array([10.0]),
                advance_fraction=0.25,
                thaw_retreat_m_per_dd=0.02,
                max_depth_m=3.0,
            )
        assert depth[0] == pytest.approx(0.0)

    def test_penetration_rate_ignores_retreat(self) -> None:
        advance = kernels.frost_penetration_rate(
            np.array([0.5]), np.array([0.49]),
        )
        retreat = kernels.frost_penetration_rate(
            np.array([0.4]), np.array([0.5]),
        )
        assert advance[0] == pytest.approx(10.0)
        assert retreat[0] == 0.0

    def test_deeper_front_means_gentler_gradient(self) -> None:
        shallow = kernels.thermal_gradient(
            np.array([-10.0]), np.array([0.2]),
            base_temp_c=4.0, min_depth_m=0.1,
        )
        deep = kernels.thermal_gradient(
            np.array([-10.0]), np.array([2.0]),
            base_temp_c=4.0, min_depth_m=0.1,
        )
        assert shallow[0] > deep[0]

    def test_warm_surface_gives_no_downward_gradient(self) -> None:
        got = kernels.thermal_gradient(
            np.array([15.0]), np.array([0.5]),
            base_temp_c=4.0, min_depth_m=0.1,
        )
        assert got[0] == 0.0


@pytest.mark.unit
class TestSnowInsulation:
    def test_deep_snow_keeps_the_front_shallower(self) -> None:
        """Snow insulates. Without this the deepest frost would be modelled
        exactly where snow is deepest, which is backwards."""
        n = 150
        cold = np.full(n, -8.0)
        # Same temperature, different precipitation: below freezing it all
        # falls as snow, so the wetter cell builds the deeper pack.
        dry = FrostHeaveHazardPipeline().run(
            _met(n_days=n, t_mean=cold, precip=0.0), _support(),
        )
        snowy = FrostHeaveHazardPipeline().run(
            _met(n_days=n, t_mean=cold, precip=8.0), _support(),
        )
        assert snowy["snowpack_swe_mm"].max() > dry["snowpack_swe_mm"].max()
        assert snowy["snow_insulation_damping"].max() > 0.0
        assert snowy["frost_depth_m"].max() < dry["frost_depth_m"].max()


@pytest.mark.unit
class TestThawWeakening:
    def test_requires_ice_to_have_formed(self) -> None:
        """A warm, wet, poorly drained day with no ice scores ~zero.

        Ice richness gates the index multiplicatively. Were it merely one
        additive term, every saturated summer day would carry a standing
        thaw-weakening signal, which is the wrong answer for a frost
        hazard.
        """
        got = kernels.thaw_weakening_index(
            np.array([1.0]), np.array([0.0]), np.array([1.0]), np.array([1.0]),
            ice_exponent=1.0, w_saturation=0.6, w_drainage=0.4,
        )
        assert got[0] == 0.0

    def test_requires_thaw(self) -> None:
        got = kernels.thaw_weakening_index(
            np.array([0.0]), np.array([1.0]), np.array([1.0]), np.array([1.0]),
            ice_exponent=1.0, w_saturation=0.6, w_drainage=0.4,
        )
        assert got[0] == 0.0

    def test_poor_drainage_weakens_more(self) -> None:
        free, impeded = kernels.thaw_weakening_index(
            np.full(2, 0.8), np.full(2, 0.7), np.full(2, 0.6),
            np.array([0.0, 1.0]),
            ice_exponent=1.0, w_saturation=0.6, w_drainage=0.4,
        )
        assert impeded > free

    def test_damage_follows_ice_accumulation_into_the_thaw(self) -> None:
        """The seasonal signature: ice builds in winter, damage lands at thaw.

        Started in autumn so the winter is fully spun up. The freezing
        index is a trailing window, so a record beginning mid-winter has
        no prior freezing history and under-resolves its first season -
        a real spin-up effect, not something to assert around.

        The claim under test is the ordering, which does not depend on
        where the record starts: peak thaw weakening comes *after* peak
        accumulated ice, and high summer carries none at all.
        """
        n = 365
        start = "2023-09-01"
        dates = pd.date_range(start, periods=n, freq="D")
        doy = dates.dayofyear.to_numpy()
        seasonal = 8.0 - 14.0 * np.cos(2 * np.pi * (doy - 15) / 365.25)
        gold = FrostHeaveHazardPipeline().run(
            _met(n_days=n, t_mean=seasonal, precip=3.0, start=start), _support(),
        )
        frame = gold.assign(
            ordinal=pd.to_datetime(gold["timestamp"]).map(pd.Timestamp.toordinal),
            month=pd.to_datetime(gold["timestamp"]).dt.month,
        )
        peak_ice = frame.loc[frame["ice_richness"].idxmax(), "ordinal"]
        peak_thaw = frame.loc[frame["thaw_weakening_index"].idxmax(), "ordinal"]
        assert peak_thaw > peak_ice

        by_month = frame.groupby("month")["thaw_weakening_index"].mean()
        # Peak weakening lands in the late-winter / spring thaw window.
        assert by_month.idxmax() in (2, 3, 4, 5)
        # High summer has no segregated ice left to melt.
        assert by_month[7] == pytest.approx(0.0, abs=1e-6)
        assert by_month[8] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.unit
class TestCumulativeHeave:
    def test_relaxes_during_a_thaw(self) -> None:
        """Accumulated heave must settle back, or every cell reads as
        permanently heaved from its first winter onward."""
        heave = np.array([40.0])
        for _ in range(40):
            heave = kernels.cumulative_heave_step(
                heave,
                heave_rate_mm_day=np.array([0.0]),
                thawing_degree_days=np.array([8.0]),
                relaxation_mm_per_dd=0.15,
                max_heave_mm=150.0,
            )
        assert heave[0] == pytest.approx(0.0)

    def test_accumulates_while_freezing(self) -> None:
        heave = np.zeros(1)
        for _ in range(10):
            heave = kernels.cumulative_heave_step(
                heave,
                heave_rate_mm_day=np.array([2.0]),
                thawing_degree_days=np.array([0.0]),
                relaxation_mm_per_dd=0.15,
                max_heave_mm=150.0,
            )
        assert heave[0] == pytest.approx(20.0)

    def test_is_capped(self) -> None:
        heave = np.array([149.0])
        heave = kernels.cumulative_heave_step(
            heave,
            heave_rate_mm_day=np.array([100.0]),
            thawing_degree_days=np.array([0.0]),
            relaxation_mm_per_dd=0.0,
            max_heave_mm=150.0,
        )
        assert heave[0] == pytest.approx(150.0)


@pytest.mark.unit
class TestSoilWaterRecovery:
    def test_local_store_recovers_during_a_dry_spell(self) -> None:
        """The flood-model trap: a local store that only ever fills.

        ``state_runner`` calls this pipeline without a hydrology frame, so
        the local branch is the production path. If it never drained or
        evapotranspired, a cell would saturate permanently and the water
        supply to the freezing front would stay pinned at its maximum for
        the rest of the record.
        """
        n = 240
        precip = np.zeros(n)
        precip[:30] = 25.0  # a wet month, then nothing
        gold = FrostHeaveHazardPipeline().run(
            _met(n_days=n, t_mean=6.0, precip=precip), _support(),
        )
        sat = gold["soil_saturation"].to_numpy()
        assert sat[:30].max() > 0.6
        assert sat[-1] < sat[:30].max() / 2


@pytest.mark.unit
class TestWaterSupply:
    def test_dry_soil_with_deep_water_table_starves_the_front(self) -> None:
        got = kernels.capillary_water_supply(
            np.array([0.0]), np.array([0.0]), np.array([0.5]),
            capillary_rise_m=1.5, saturation_weight=0.6, groundwater_weight=0.5,
        )
        assert got[0] == 0.0

    def test_wetter_soil_supplies_more(self) -> None:
        dry, wet = kernels.capillary_water_supply(
            np.array([0.1, 0.9]), np.array([0.2, 0.2]), np.array([0.5, 0.5]),
            capillary_rise_m=1.5, saturation_weight=0.6, groundwater_weight=0.5,
        )
        assert wet > dry


@pytest.mark.unit
class TestGradients:
    def test_siltier_soil_heaves_more(self) -> None:
        n = 200
        doy = np.arange(n)
        seasonal = 2.0 - 12.0 * np.cos(2 * np.pi * doy / 365.25)
        sandy = FrostHeaveHazardPipeline().run(
            _met(n_days=n, t_mean=seasonal), _support(silt_fraction=0.05),
        )
        silty = FrostHeaveHazardPipeline().run(
            _met(n_days=n, t_mean=seasonal), _support(silt_fraction=0.8),
        )
        assert silty["cumulative_heave_mm"].max() > sandy["cumulative_heave_mm"].max()

    def test_a_never_freezing_cell_produces_no_heave(self) -> None:
        gold = FrostHeaveHazardPipeline().run(
            _met(n_days=120, t_mean=18.0), _support(),
        )
        assert gold["cumulative_heave_mm"].max() == pytest.approx(0.0)
        assert gold["frost_depth_m"].max() == pytest.approx(0.0)


@pytest.mark.unit
class TestHydrologyBranch:
    def test_upstream_saturation_is_used_when_supplied(self) -> None:
        n = 120
        met = _met(n_days=n, t_mean=-5.0, precip=0.0)
        hydro = met[["h3_index_res9", "date"]].copy()
        hydro["saturation_ratio"] = 0.95
        hydro["drainage_mm"] = 2.0
        dry_local = FrostHeaveHazardPipeline().run(met, _support())
        with_upstream = FrostHeaveHazardPipeline().run(
            met, _support(), hydrology_df=hydro,
        )
        assert with_upstream["soil_saturation"].mean() > dry_local[
            "soil_saturation"
        ].mean()

    def test_cells_without_upstream_rows_keep_the_local_branch(self) -> None:
        """A run may mix cells that have upstream hydrology with cells that
        do not; the ones that do not must be unaffected."""
        other = "89283082805ffff"
        met = pd.concat([
            _met(n_days=100, t_mean=-5.0),
            _met(n_days=100, t_mean=-5.0, cell=other),
        ], ignore_index=True)
        support = pd.concat([_support(), _support(cell=other)], ignore_index=True)
        hydro = met[met["h3_index_res9"] == CELL][
            ["h3_index_res9", "date"]
        ].copy()
        hydro["saturation_ratio"] = 0.99
        hydro["drainage_mm"] = 1.0

        mixed = FrostHeaveHazardPipeline().run(met, support, hydrology_df=hydro)
        plain = FrostHeaveHazardPipeline().run(met, support)
        for frame in (mixed, plain):
            frame.sort_values(["h3_index_res9", "date"], inplace=True)
        np.testing.assert_allclose(
            mixed[mixed["h3_index_res9"] == other]["soil_saturation"].to_numpy(),
            plain[plain["h3_index_res9"] == other]["soil_saturation"].to_numpy(),
        )


@pytest.mark.unit
class TestConfigValidation:
    @pytest.mark.parametrize(
        ("fn", "kwargs", "match"),
        [
            (kernels.segregation_potential,
             {"optimal_rate_mm_day": 8.0, "rate_sigma_mm_day": 0.0},
             "rate_sigma_mm_day"),
            (kernels.frost_depth_from_index,
             {"coefficient_m_per_sqrt_dd": 0.0, "max_depth_m": 3.0},
             "coefficient_m_per_sqrt_dd"),
        ],
    )
    def test_invalid_parameters_raise(self, fn, kwargs, match) -> None:
        n = 3
        args = (
            (np.full(n, 0.5), np.full(n, 0.5), np.full(n, 5.0))
            if fn is kernels.segregation_potential
            else (np.full(n, 100.0),)
        )
        with pytest.raises(ValueError, match=match):
            fn(*args, **kwargs)

    def test_execution_panel_size_is_floored_at_one(self) -> None:
        config = FrostHeaveHazardModelConfig()
        config.execution.max_cells_per_panel = 0
        gold = FrostHeaveHazardPipeline(config).run(_met(n_days=60), _support())
        assert len(gold) == 60


@pytest.mark.unit
class TestCyclicLoosening:
    """The cycling index term, which had no test while it carried 0.12.

    The term weighed ``freeze_thaw_cycles_30d`` directly. That count comes
    from ``freeze_thaw_transition_support``, which reads surface
    temperature and nothing else, so it is a property of the AIR: two
    cells under identical weather score identically however differently
    they can heave. Measured on the conformance fixture, a clean sand and
    a lensing silt both read 1.25 cycles/30 d - a ratio of exactly 1.00 -
    and the term then supplied 80 % of the sand regime's whole index.
    """

    def test_the_gate_separates_sand_from_silt_under_one_weather(self) -> None:
        """THE DEFECT, pinned. Same count, different soil, different term."""
        cycles = np.full(5, 6.0)
        silt = kernels.cyclic_loosening_index(
            cycles, np.full(5, 0.5825), window_days=30,
        )
        sand = kernels.cyclic_loosening_index(
            cycles, np.full(5, 0.0315), window_days=30,
        )
        # The raw counts are equal; only the gate can tell these apart.
        assert silt[0] / sand[0] == pytest.approx(0.5825 / 0.0315, rel=1e-9)
        assert silt[0] > sand[0]

    def test_frost_immune_ground_cannot_accrue_cycling_damage(self) -> None:
        """A zero-susceptibility soil scores exactly zero, not merely less."""
        got = kernels.cyclic_loosening_index(
            np.full(4, 30.0), np.zeros(4), window_days=30,
        )
        assert np.all(got == 0.0)

    def test_the_count_is_normalised_by_its_own_window(self) -> None:
        got = kernels.cyclic_loosening_index(
            np.array([0.0, 15.0, 30.0]), np.ones(3), window_days=30,
        )
        assert got == pytest.approx([0.0, 0.5, 1.0])

    def test_it_stays_in_the_unit_interval(self) -> None:
        """The index kernel clips to [0, 1], so a term must arrive bounded."""
        got = kernels.cyclic_loosening_index(
            np.array([-5.0, 45.0]), np.array([1.0, 1.0]), window_days=30,
        )
        assert got.min() >= 0.0
        assert got.max() <= 1.0

    def test_a_non_positive_window_raises(self) -> None:
        with pytest.raises(ValueError, match="window_days"):
            kernels.cyclic_loosening_index(
                np.ones(3), np.ones(3), window_days=0,
            )

    def test_the_pipeline_emits_the_gated_term_and_the_raw_count(self) -> None:
        """Both columns ship: the raw count is the honest weather diagnostic.

        It is only as an index TERM that the count needs the gate, so the
        ungated column stays available and unchanged.
        """
        gold = FrostHeaveHazardPipeline().run(
            _met(n_days=120), _support(silt_fraction=0.65, clay_fraction=0.10),
        )
        assert "cyclic_loosening_index" in gold.columns
        assert "freeze_thaw_cycles_30d" in gold.columns
        susceptibility = gold["frost_susceptibility"].to_numpy(float)
        expected = (
            np.clip(gold["freeze_thaw_cycles_30d"].to_numpy(float) / 30.0, 0, 1)
            * susceptibility
        )
        assert gold["cyclic_loosening_index"].to_numpy(float) == pytest.approx(
            expected, abs=1e-6,
        )

    def test_the_index_weighs_the_gated_term_not_the_raw_count(self) -> None:
        """Two runs differing ONLY in susceptibility must differ in the index.

        Ungated they could not: the met frame is identical, so the cycle
        count is identical, and the term entered both indices equally.
        """
        # Weather that actually CROSSES freezing, or the count is zero for
        # both and the comparison passes on 0 == 0 while testing nothing.
        # The default fixture holds steady at -6 C and never cycles.
        n_days = 120
        swing = 4.0 * np.sin(np.arange(n_days) / 8.0 * 2 * np.pi)
        met = _met(n_days=n_days, t_mean=swing, diurnal=4.0)
        silt = FrostHeaveHazardPipeline().run(
            met, _support(silt_fraction=0.65, clay_fraction=0.10),
        )
        sand = FrostHeaveHazardPipeline().run(
            met, _support(silt_fraction=0.03, clay_fraction=0.02),
        )
        # Precondition: the cycling is real, not an empty window.
        assert silt["freeze_thaw_cycles_30d"].max() > 0.0
        # Precondition: the ungated count really is the same for both.
        assert silt["freeze_thaw_cycles_30d"].to_numpy(float) == pytest.approx(
            sand["freeze_thaw_cycles_30d"].to_numpy(float),
        )
        assert (
            silt["cyclic_loosening_index"].sum()
            > sand["cyclic_loosening_index"].sum()
        )

    def test_the_dead_sigmoid_parameters_are_gone(self) -> None:
        """A knob that looks live and is not misleads whoever tunes next.

        eec7f5b removed the squash from the index but left ``scale`` and
        ``center`` in the signature and the config, passed on every call
        and read by nothing.
        """
        config = FrostHeaveHazardModelConfig()
        assert not hasattr(config.hazard_index, "sigmoid_scale")
        assert not hasattr(config.hazard_index, "sigmoid_center")
        with pytest.raises(TypeError):
            kernels.frost_heave_index(
                np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2),
                np.zeros(2), np.zeros(2),
                c1=1.0, c2=0.0, c3=0.0, c4=0.0, c5=0.0, c6=0.0,
                scale=0.18, center=0.42,
            )

    def test_zero_forcing_returns_exactly_zero(self) -> None:
        """What the squash used to cost: sigmoid((0 - 0.42) / 0.18) = 0.0884."""
        got = kernels.frost_heave_index(
            np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3),
            np.zeros(3), np.zeros(3),
            c1=0.46, c2=0.18, c3=0.24, c4=0.12, c5=0.0, c6=0.0,
        )
        assert np.all(got == 0.0)
