"""Physics and contract tests for the Salt Spray / Marine Aerosol model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.hazards.salt_spray import kernels
from hazard_platform.hazards.salt_spray.config import SaltSprayHazardModelConfig
from hazard_platform.hazards.salt_spray.pipeline import SaltSprayHazardPipeline
from hazard_platform.hazards.salt_spray.schemas import HAZARD_DAILY_SALT_SPRAY

CELL = "89283082803ffff"
COAST_BEARING = 200.0


def _met(
    n_days: int = 365,
    *,
    cell: str = CELL,
    wind: float | np.ndarray = 12.0,
    direction: float | np.ndarray = COAST_BEARING,
    precip: float | np.ndarray = 1.0,
    rh: float = 85.0,
    t_mean: float = 12.0,
    radiation: float = 180.0,
    start: str = "2024-01-01",
) -> pd.DataFrame:
    dates = pd.date_range(start, periods=n_days, freq="D")

    def _arr(value: float | np.ndarray) -> np.ndarray:
        return (np.full(n_days, value, dtype=np.float64)
                if np.isscalar(value) else np.asarray(value, dtype=np.float64))

    return pd.DataFrame({
        "h3_index_res9": cell,
        "date": dates,
        "temperature_min_c": np.full(n_days, t_mean - 5.0),
        "temperature_max_c": np.full(n_days, t_mean + 5.0),
        "precipitation_mm": _arr(precip),
        "relative_humidity_pct": np.full(n_days, rh),
        "wind_speed_mps": _arr(wind),
        "wind_direction_deg": _arr(direction),
        "radiation_wm2": np.full(n_days, radiation),
    })


def _support(
    *,
    cell: str = CELL,
    distance_to_coast_km: float = 2.0,
    coast_bearing_deg: float = COAST_BEARING,
    fetch_km: float = 80.0,
    open_water_fraction: float = 0.7,
    wind_exposure: float = 0.6,
) -> pd.DataFrame:
    return pd.DataFrame([{
        "h3_index_res9": cell,
        "grid_cell_id": "cell-0",
        "h3_res7": "res7",
        "h3_res8": "res8",
        "centroid_lat": 41.4,
        "centroid_lon": -71.5,
        "distance_to_coast_km": distance_to_coast_km,
        "coast_bearing_deg": coast_bearing_deg,
        "fetch_km": fetch_km,
        "open_water_fraction": open_water_fraction,
        "wind_exposure": wind_exposure,
        "canopy_fraction": 0.2,
    }])


@pytest.mark.unit
class TestSchemaAndContract:
    def test_output_matches_registered_schema_exactly(self) -> None:
        gold = SaltSprayHazardPipeline().run(_met(), _support())
        assert list(gold.columns) == [f.name for f in HAZARD_DAILY_SALT_SPRAY.fields]

    def test_row_count_matches_input(self) -> None:
        gold = SaltSprayHazardPipeline().run(_met(n_days=120), _support())
        assert len(gold) == 120

    def test_empty_input_returns_empty_frame(self) -> None:
        assert SaltSprayHazardPipeline().run(_met().iloc[:0], _support()).empty

    def test_cell_without_support_is_skipped(self) -> None:
        gold = SaltSprayHazardPipeline().run(
            _met(), _support(cell="89283082807ffff"),
        )
        assert gold.empty

    def test_index_is_bounded(self) -> None:
        gold = SaltSprayHazardPipeline().run(_met(), _support())
        assert gold["salt_spray_hazard_index"].between(0.0, 1.0).all()

    def test_emits_the_columns_corrosion_consumes(self) -> None:
        """The handoff: this table can replace corrosion's chemistry stub."""
        from hazard_platform.hazards.corrosion.pipeline import (
            CorrosionHazardPipeline,
        )
        gold = SaltSprayHazardPipeline().run(_met(n_days=120), _support())
        chem = gold[[
            "h3_index_res9", "date",
            "chloride_dry_mg_m2_day", "chloride_wet_mg_m2_day",
            "chloride_total_mg_m2_day", "chloride_concentration_mg_l",
        ]]
        support = _support()
        support["marine_exposure_index"] = 0.8
        # Corrosion accepts it without adaptation.
        out = CorrosionHazardPipeline().run(_met(n_days=120), chem, support)
        assert len(out) == 120
        assert out["chloride_loading"].notna().all()


@pytest.mark.unit
class TestGeneration:
    """Whitecap source: violently nonlinear in wind, and threshold-gated."""

    def test_below_threshold_generates_nothing(self) -> None:
        got = kernels.whitecap_fraction(
            np.array([0.0, 1.5, 3.0]),
            coefficient=3.84e-6, exponent=3.41, threshold_mps=3.0,
        )
        assert np.all(got == 0.0)

    def test_is_steeply_superlinear_in_wind(self) -> None:
        """Doubling the wind multiplies the source by far more than two.

        This is why a handful of windy days dominates a cell's annual salt
        budget, and what a distance-only exposure cannot express.
        """
        low, high = kernels.whitecap_fraction(
            np.array([8.0, 16.0]),
            coefficient=3.84e-6, exponent=3.41, threshold_mps=3.0,
        )
        assert high > 10.0 * low

    def test_source_needs_all_four_factors(self) -> None:
        """Whitecaps, an onshore path, water upwind, and fetch."""
        base = {
            "fetch_km": np.full(1, 50.0),
            "fetch_reference_km": 50.0,
            # 1.0 keeps the whitecap term un-rescaled, so this test still reads
            # as "each factor is necessary" rather than smuggling in the
            # reference normalisation it is not about.
            "whitecap_reference": 1.0,
        }
        full = kernels.source_strength(
            np.full(1, 0.2), np.full(1, 1.0), np.full(1, 1.0), **base,
        )[0]
        assert full > 0.0
        for whitecap, alignment, owf in (
            (0.0, 1.0, 1.0), (0.2, 0.0, 1.0), (0.2, 1.0, 0.0),
        ):
            got = kernels.source_strength(
                np.full(1, whitecap), np.full(1, alignment),
                np.full(1, owf), **base,
            )[0]
            assert got == 0.0

    def test_short_fetch_limits_the_source(self) -> None:
        near, far = kernels.source_strength(
            np.full(2, 0.2), np.full(2, 1.0), np.full(2, 1.0),
            fetch_km=np.array([5.0, 50.0]), fetch_reference_km=50.0,
            whitecap_reference=1.0,
        )
        assert far > near


@pytest.mark.unit
class TestOnshoreGate:
    """The model's most consequential departure from a distance decay."""

    def test_offshore_wind_delivers_nothing(self) -> None:
        """A gale blowing off the land carries no salt, however hard."""
        got = kernels.onshore_alignment(
            np.array([COAST_BEARING + 180.0]), np.array([COAST_BEARING]),
            exponent=2.0,
        )
        assert got[0] == 0.0

    def test_perfectly_onshore_is_unity(self) -> None:
        got = kernels.onshore_alignment(
            np.array([COAST_BEARING]), np.array([COAST_BEARING]), exponent=2.0,
        )
        assert got[0] == pytest.approx(1.0)

    def test_gate_closes_at_ninety_degrees(self) -> None:
        got = kernels.onshore_alignment(
            np.array([COAST_BEARING + 90.0, COAST_BEARING + 120.0]),
            np.full(2, COAST_BEARING), exponent=2.0,
        )
        assert np.allclose(got, 0.0)

    def test_pipeline_ranks_windward_above_lee_at_equal_wind(self) -> None:
        """Direction beats proximity - the headline claim.

        Identical wind speed, identical everything else: one cell has the
        wind coming off the water, the other has it coming off the land.
        A distance-only exposure would score them the same.
        """
        onshore = SaltSprayHazardPipeline().run(
            _met(n_days=180, wind=14.0, direction=COAST_BEARING), _support(),
        )
        offshore = SaltSprayHazardPipeline().run(
            _met(n_days=180, wind=14.0, direction=COAST_BEARING + 180.0),
            _support(),
        )
        assert offshore["total_deposition_mg_m2_day"].max() == pytest.approx(0.0)
        assert onshore["total_deposition_mg_m2_day"].max() > 0.0
        assert (
            onshore["surface_salt_load_mg_m2"].max()
            > offshore["surface_salt_load_mg_m2"].max()
        )

    def test_a_windward_inland_cell_can_beat_a_lee_shoreline_cell(self) -> None:
        """The ranking inversion the static distance form gets backwards."""
        lee_shore = SaltSprayHazardPipeline().run(
            _met(n_days=180, wind=14.0, direction=COAST_BEARING + 180.0),
            _support(distance_to_coast_km=0.2),
        )
        windward_inland = SaltSprayHazardPipeline().run(
            _met(n_days=180, wind=14.0, direction=COAST_BEARING),
            _support(distance_to_coast_km=10.0),
        )
        assert (
            windward_inland["surface_salt_load_mg_m2"].max()
            > lee_shore["surface_salt_load_mg_m2"].max()
        )


@pytest.mark.unit
class TestTransport:
    def test_decay_length_stretches_with_wind(self) -> None:
        calm, gale = kernels.transport_decay_length_km(
            np.array([0.0, 20.0]), base_length_km=2.0, wind_reference_mps=10.0,
        )
        assert calm == pytest.approx(2.0)
        assert gale == pytest.approx(6.0)

    def test_concentration_falls_with_distance(self) -> None:
        got = kernels.airborne_concentration(
            np.full(3, 0.5), np.array([0.0, 5.0, 30.0]), np.full(3, 4.0),
            np.zeros(3), shelter_weight=0.5,
        )
        assert got[0] > got[1] > got[2]

    def test_shelter_reduces_what_arrives(self) -> None:
        exposed, sheltered = kernels.airborne_concentration(
            np.full(2, 0.5), np.full(2, 2.0), np.full(2, 4.0),
            np.array([0.0, 1.0]), shelter_weight=0.5,
        )
        assert exposed > sheltered

    def test_pipeline_decays_inland(self) -> None:
        # 8 m/s, not 14. Surface load is clipped at
        # ``max_surface_load_mg_m2`` (2000, IEC 60815's heavy-pollution ESDD),
        # and once the deposition fluxes were calibrated against NADP a
        # sustained 14 m/s onshore wind REACHES that cap - correctly, a gale
        # does contaminate insulators to heavy pollution. But both cells then
        # sit at 2000 and the comparison measures the clip instead of the
        # decay. At 8 m/s the load plateaus near 1100 and stays
        # discriminating. See ``test_sustained_storm_forcing_reaches_the_cap``.
        near = SaltSprayHazardPipeline().run(
            _met(n_days=180, wind=8.0), _support(distance_to_coast_km=0.5),
        )
        far = SaltSprayHazardPipeline().run(
            _met(n_days=180, wind=8.0), _support(distance_to_coast_km=30.0),
        )
        assert (
            near["airborne_salt_concentration"].mean()
            > far["airborne_salt_concentration"].mean()
        )
        assert (
            near["surface_salt_load_mg_m2"].max()
            > far["surface_salt_load_mg_m2"].max()
        )


@pytest.mark.unit
class TestRainIsNonMonotonic:
    """Light rain is the worst case - not none, and not a downpour."""

    def test_rain_below_the_threshold_removes_nothing(self) -> None:
        got = kernels.washoff_efficiency(
            np.array([0.0, 0.5, 1.0]),
            threshold_mm=1.0, reference_mm=8.0, max_efficiency=0.9,
        )
        assert np.all(got == 0.0)

    def test_washoff_saturates_above_the_threshold(self) -> None:
        got = kernels.washoff_efficiency(
            np.array([2.0, 10.0, 50.0, 200.0]),
            threshold_mm=1.0, reference_mm=8.0, max_efficiency=0.9,
        )
        assert got[0] < got[1] < got[2] < got[3] <= 0.9

    def test_net_surface_load_peaks_at_light_rain(self) -> None:
        """The non-monotonicity, asserted end to end on one day.

        A monotone treatment in either direction ranks cells wrongly: dry
        days deposit less, heavy rain washes clean, and the drizzle in
        between both delivers salt and leaves it in place.
        """
        rain = np.array([0.0, 0.5, 2.0, 5.0, 15.0, 40.0])
        wet = kernels.wet_deposition(
            np.full(rain.size, 0.5), rain,
            max_flux_mg_m2_day=60.0, scavenging_reference_mm=3.0,
        )
        washoff = kernels.washoff_efficiency(
            rain, threshold_mm=1.0, reference_mm=8.0, max_efficiency=0.9,
        )
        net = kernels.surface_salt_load_step(
            np.full(rain.size, 100.0),
            deposition_mg_m2=wet, washoff_fraction=washoff,
            decay_fraction=0.01, max_load_mg_m2=1000.0,
        )
        peak = int(np.argmax(net))
        assert rain[peak] == pytest.approx(0.5)
        assert net[peak] > net[0], "drizzle must beat a dry day"
        assert net[peak] > net[-1], "drizzle must beat a downpour"

    def test_pipeline_load_peaks_at_drizzle(self) -> None:
        # 8 m/s for the reason given in ``test_pipeline_decays_inland``: at 14
        # every precipitation level pins to the 2000 cap, so the drizzle peak
        # this test exists to find is clipped flat and invisible.
        loads = {}
        for precip in (0.0, 0.5, 3.0, 20.0):
            gold = SaltSprayHazardPipeline().run(
                _met(n_days=180, wind=8.0, precip=precip), _support(),
            )
            loads[precip] = gold["surface_salt_load_mg_m2"].max()
        assert loads[0.5] > loads[0.0]
        assert loads[0.5] > loads[20.0]


@pytest.mark.unit
class TestTheSurfaceLoadCap:
    """What ``max_surface_load_mg_m2`` is, which has changed twice.

    Originally the source term carried the raw Monahan whitecap FRACTION -
    about 0.01 at 10 m/s - so every flux came out two to three orders of
    magnitude low and no weather could drive a surface anywhere near the cap.
    Calibrating the fluxes against NADP wet chloride fixed that and the cap
    became reachable under storm forcing, which is what the previous version
    of this class pinned.

    Calibrating the DRY arm against NADP TDep then cut ``max_dry_flux`` 12.7x,
    and the cap stopped binding again - this time correctly. Measured on
    sustained 180-day forcing at 0.5 km from the coast, the load
    equilibrated at 1300 mg/m2 at 14 m/s and only 1588 at 40 m/s, against a
    cap of 2000. So the cap was no longer a limit the model reaches; it was
    a guard on the recursion.

    That reclassification matters beyond this test: **every surface load
    previously reported AT the cap was an artefact of the uncalibrated dry
    flux, not a physical saturation.**

    THE THIRD CHANGE IS THE UPWIND WATER FIX. The source term's necessary
    open-water factor was the WITHIN-CELL NLCD fraction, which this
    fixture sets to 0.7, so every number above was 0.7 of the generation
    the model should have had - and on a real cell with no pond in it, 0.0
    of it. With the measured ocean distance supplying the factor instead
    the fixture's upwind water is 1.0, generation rises by exactly
    1 / 0.7, and the loads move with it: 1857 at 14 m/s and the cap AT
    2000 by 40 m/s. So the cap binds again under extreme forcing, and this
    time it is neither an uncalibrated-flux artefact nor dead code.

    The guard still has to be live rather than dead code at ORDINARY
    forcing too, so the last test forces it with a large flux.
    """

    def test_sustained_forcing_equilibrates_below_the_cap(self) -> None:
        gold = SaltSprayHazardPipeline().run(
            _met(n_days=180, wind=14.0), _support(distance_to_coast_km=0.5),
        )
        cap = SaltSprayHazardModelConfig().deposition.max_surface_load_mg_m2
        peak = gold["surface_salt_load_mg_m2"].max()
        assert peak == pytest.approx(1857.0, abs=25.0), (
            "the equilibrium load moved; it moves with max_dry_flux and "
            "with the upwind open-water factor, which is 1.0 here because "
            "the fixture gives a finite distance_to_coast_km"
        )
        assert peak < cap

    def test_extreme_wind_reaches_the_cap(self) -> None:
        """40 m/s sustained for half a year is past any real forcing.

        It used to stop at 1588 against a 2000 cap, and that was with the
        source term throttled to 0.7 by a within-cell water fraction it
        should never have been reading. With the upwind factor at 1.0 the
        load reaches the cap here - so the ordering this class really
        pins is: ordinary forcing well below, sustained storm forcing
        near, and only unphysical forcing at it.

        The source still saturates in WIND because it is normalised by
        the whitecap fraction at the reference speed, so beyond 10 m/s
        only the deposition velocity rises - which is why 40 m/s is not
        far above 14 m/s rather than three times it.
        """
        gold = SaltSprayHazardPipeline().run(
            _met(n_days=180, wind=40.0), _support(distance_to_coast_km=0.5),
        )
        cap = SaltSprayHazardModelConfig().deposition.max_surface_load_mg_m2
        assert gold["surface_salt_load_mg_m2"].max() == pytest.approx(cap)

    def test_ordinary_forcing_stays_well_below_the_cap(self) -> None:
        """...and a breeze must not approach it, or it is a constant."""
        gold = SaltSprayHazardPipeline().run(
            _met(n_days=180, wind=8.0), _support(distance_to_coast_km=0.5),
        )
        cap = SaltSprayHazardModelConfig().deposition.max_surface_load_mg_m2
        assert gold["surface_salt_load_mg_m2"].max() < 0.9 * cap

    def test_the_guard_still_clips_when_the_flux_is_large(self) -> None:
        """A cap no configuration can reach is dead code, not a guard."""
        config = SaltSprayHazardModelConfig()
        config.deposition.max_dry_flux_mg_m2_day = 200.0
        gold = SaltSprayHazardPipeline(config).run(
            _met(n_days=180, wind=14.0), _support(distance_to_coast_km=0.5),
        )
        cap = config.deposition.max_surface_load_mg_m2
        assert gold["surface_salt_load_mg_m2"].max() == pytest.approx(cap)


@pytest.mark.unit
class TestSurfaceLoadRecovery:
    def test_background_decay_drains_a_loaded_surface_without_rain(self) -> None:
        """Washoff alone is not a sufficient recovery term.

        A dry cell never gets the rain that drives washoff, so without the
        background loss it would ratchet to its cap and report a
        permanently maximal contamination for anywhere it had ever blown
        onshore.
        """
        load = np.array([1000.0])
        for _ in range(600):
            load = kernels.surface_salt_load_step(
                load,
                deposition_mg_m2=np.zeros(1),
                washoff_fraction=np.zeros(1),
                decay_fraction=0.01,
                max_load_mg_m2=2000.0,
            )
        assert load[0] < 10.0

    def test_zero_background_decay_would_never_drain(self) -> None:
        """Documents why the default is non-zero."""
        load = np.array([1000.0])
        for _ in range(600):
            load = kernels.surface_salt_load_step(
                load,
                deposition_mg_m2=np.zeros(1),
                washoff_fraction=np.zeros(1),
                decay_fraction=0.0,
                max_load_mg_m2=2000.0,
            )
        assert load[0] == pytest.approx(1000.0)

    def test_load_is_capped(self) -> None:
        load = kernels.surface_salt_load_step(
            np.array([1900.0]),
            deposition_mg_m2=np.array([10_000.0]),
            washoff_fraction=np.zeros(1),
            decay_fraction=0.0,
            max_load_mg_m2=2000.0,
        )
        assert load[0] == pytest.approx(2000.0)

    def test_pipeline_load_relaxes_after_an_onshore_spell(self) -> None:
        n = 400
        wind = np.where(np.arange(n) < 60, 18.0, 0.0)
        gold = SaltSprayHazardPipeline().run(
            _met(n_days=n, wind=wind, precip=0.0), _support(),
        )
        load = gold["surface_salt_load_mg_m2"].to_numpy()
        assert load[:80].max() > 0.0
        assert load[-1] < load[:80].max() / 10.0


@pytest.mark.unit
class TestFlashover:
    def test_needs_both_salt_and_wetness(self) -> None:
        """Dry salt insulates; a clean wet surface conducts nothing."""
        dry_salted = kernels.flashover_risk(
            np.array([0.2]), np.array([0.0]),
            esdd_reference_mg_cm2=0.1, wetness_exponent=1.5,
        )
        clean_wet = kernels.flashover_risk(
            np.array([0.0]), np.array([1.0]),
            esdd_reference_mg_cm2=0.1, wetness_exponent=1.5,
        )
        salted_wet = kernels.flashover_risk(
            np.array([0.2]), np.array([1.0]),
            esdd_reference_mg_cm2=0.1, wetness_exponent=1.5,
        )
        assert dry_salted[0] == 0.0
        assert clean_wet[0] == 0.0
        assert salted_wet[0] > 0.0

    def test_esdd_conversion_is_per_cm2(self) -> None:
        """mg/m2 of chloride to mg/cm2 of NaCl, the IEC 60815 unit."""
        got = kernels.equivalent_salt_deposit_density(
            np.array([10_000.0]), chloride_to_nacl=1.65,
        )
        assert got[0] == pytest.approx(1.65)


@pytest.mark.unit
class TestWindGoldBranch:
    def test_uses_sustained_speed_not_the_gust(self) -> None:
        """Feeding a gust into a 3.4-power law overestimates the source.

        The wind gold carries both; the model must take the sustained
        column. Constructed so the two differ by a large factor, with the
        gust deliberately the larger.
        """
        n = 120
        met = _met(n_days=n, wind=4.0, direction=COAST_BEARING)
        wind_gold = met[["h3_index_res9", "date"]].copy()
        wind_gold["wind_speed_coastal_adj_mps"] = 8.0
        wind_gold["wind_speed_gust_mps"] = 24.0
        wind_gold["wind_direction_deg"] = COAST_BEARING

        gold = SaltSprayHazardPipeline().run(met, _support(), wind_gold_df=wind_gold)
        assert gold["wind_speed_mps"].max() == pytest.approx(8.0)

        # Generation runs on the sustained speed times the
        # overland-to-overwater ratio - the whitecap law wants the wind
        # over the sea - so the expectation carries that factor. The gust
        # is still the thing being excluded.
        ratio = SaltSprayHazardModelConfig().generation.marine_wind_ratio
        expected = kernels.whitecap_fraction(
            np.array([8.0 * ratio]),
            coefficient=3.84e-6, exponent=3.41, threshold_mps=3.0,
        )[0]
        # The emitted column is rounded to 6 decimals, so compare at that
        # granularity rather than tighter.
        assert gold["whitecap_fraction"].max() == pytest.approx(expected, abs=1e-6)
        # And emphatically not what the gust would have produced.
        gust_would_give = kernels.whitecap_fraction(
            np.array([24.0 * ratio]),
            coefficient=3.84e-6, exponent=3.41, threshold_mps=3.0,
        )[0]
        assert gust_would_give > 20.0 * expected

    def test_generation_prefers_the_open_exposure_wind(self) -> None:
        """Two winds, and the whitecap law must take the open one.

        The site-adjusted column carries the RECEPTOR's terrain roughness,
        which does not decide whether waves break offshore. On the
        180-cell NADP transect that correction took the median wind from
        4.20 to 3.27 m/s against a 3.0 m/s threshold in a 3.41-power law,
        and the median whitecap fraction came out as exactly zero.
        """
        n = 60
        met = _met(n_days=n, wind=4.0, direction=COAST_BEARING)
        wind_gold = met[["h3_index_res9", "date"]].copy()
        wind_gold["wind_speed_raw_mps"] = 9.0
        wind_gold["wind_speed_terrain_adj_mps"] = 5.0
        wind_gold["wind_speed_coastal_adj_mps"] = 5.1
        wind_gold["wind_direction_deg"] = COAST_BEARING

        gold = SaltSprayHazardPipeline().run(met, _support(), wind_gold_df=wind_gold)
        ratio = SaltSprayHazardModelConfig().generation.marine_wind_ratio
        # Deposition still happens AT THE CELL, so that keeps the site wind.
        assert gold["wind_speed_mps"].max() == pytest.approx(5.1)
        # Generation takes the open-exposure wind, scaled to the sea.
        assert gold["generation_wind_mps"].max() == pytest.approx(9.0 * ratio)
        expected = kernels.whitecap_fraction(
            np.array([9.0 * ratio]),
            coefficient=3.84e-6, exponent=3.41, threshold_mps=3.0,
        )[0]
        assert gold["whitecap_fraction"].max() == pytest.approx(expected, abs=1e-6)

    def test_the_marine_ratio_does_not_touch_deposition(self) -> None:
        """It is a GENERATION constant. If it moved the site wind too it
        would be silently inflating the deposition velocity as well."""
        n = 60
        met = _met(n_days=n, wind=4.0, direction=COAST_BEARING)
        wind_gold = met[["h3_index_res9", "date"]].copy()
        wind_gold["wind_speed_raw_mps"] = 9.0
        wind_gold["wind_speed_coastal_adj_mps"] = 5.1
        wind_gold["wind_direction_deg"] = COAST_BEARING

        config = SaltSprayHazardModelConfig()
        config.generation.marine_wind_ratio = 2.0
        gold = SaltSprayHazardPipeline(config).run(
            met, _support(), wind_gold_df=wind_gold,
        )
        assert gold["wind_speed_mps"].max() == pytest.approx(5.1)
        assert gold["generation_wind_mps"].max() == pytest.approx(18.0)

    def test_falls_back_to_met_wind_when_no_gold(self) -> None:
        met = _met(n_days=60, wind=9.0)
        gold = SaltSprayHazardPipeline().run(met, _support())
        assert gold["wind_speed_mps"].max() == pytest.approx(9.0)

    def test_cells_without_wind_gold_keep_the_met_fallback(self) -> None:
        other = "89283082805ffff"
        n = 90
        met = pd.concat([
            _met(n_days=n, wind=6.0),
            _met(n_days=n, wind=6.0, cell=other),
        ], ignore_index=True)
        support = pd.concat([_support(), _support(cell=other)], ignore_index=True)
        wind_gold = met[met["h3_index_res9"] == CELL][
            ["h3_index_res9", "date"]
        ].copy()
        wind_gold["wind_speed_coastal_adj_mps"] = 20.0
        wind_gold["wind_direction_deg"] = COAST_BEARING

        gold = SaltSprayHazardPipeline().run(met, support, wind_gold_df=wind_gold)
        covered = gold[gold["h3_index_res9"] == CELL]
        uncovered = gold[gold["h3_index_res9"] == other]
        assert covered["wind_speed_mps"].max() == pytest.approx(20.0)
        assert uncovered["wind_speed_mps"].max() == pytest.approx(6.0)

    def test_gold_without_a_speed_column_falls_back(self) -> None:
        n = 60
        met = _met(n_days=n, wind=7.0)
        wind_gold = met[["h3_index_res9", "date"]].copy()
        wind_gold["something_else"] = 1.0
        gold = SaltSprayHazardPipeline().run(met, _support(), wind_gold_df=wind_gold)
        assert gold["wind_speed_mps"].max() == pytest.approx(7.0)


@pytest.mark.unit
class TestConfigValidation:
    @pytest.mark.parametrize(
        ("fn", "args", "kwargs", "match"),
        [
            (kernels.whitecap_fraction, (np.full(3, 10.0),),
             {"coefficient": 0.0, "exponent": 3.41, "threshold_mps": 3.0},
             "coefficient"),
            (kernels.onshore_alignment, (np.zeros(3), np.zeros(3)),
             {"exponent": 0.0}, "exponent"),
            (kernels.transport_decay_length_km, (np.full(3, 10.0),),
             {"base_length_km": 0.0, "wind_reference_mps": 10.0},
             "base_length_km"),
            (kernels.washoff_efficiency, (np.full(3, 5.0),),
             {"threshold_mm": 1.0, "reference_mm": 0.0, "max_efficiency": 0.9},
             "reference_mm"),
        ],
    )
    def test_invalid_parameters_raise(self, fn, args, kwargs, match) -> None:
        with pytest.raises(ValueError, match=match):
            fn(*args, **kwargs)

    def test_background_decay_must_be_below_one(self) -> None:
        with pytest.raises(ValueError, match="decay_fraction"):
            kernels.surface_salt_load_step(
                np.zeros(1), deposition_mg_m2=np.zeros(1),
                washoff_fraction=np.zeros(1), decay_fraction=1.0,
                max_load_mg_m2=100.0,
            )

    def test_execution_panel_size_is_floored_at_one(self) -> None:
        config = SaltSprayHazardModelConfig()
        config.execution.max_cells_per_panel = 0
        gold = SaltSprayHazardPipeline(config).run(_met(n_days=90), _support())
        assert len(gold) == 90
