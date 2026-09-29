"""Physics and contract tests for the Galloping Support hazard model.

The tests are organised around the claims that justify this model existing
next to Ice Accretion, Wind Loading and Line Slap:

1. galloping is a COINCIDENCE of ice and wind - neither alone does it;
2. deposit SHAPE governs, not deposit mass, so the response to ice load is
   NON-MONOTONIC and a heavy rime load can be safer than a light glaze one;
3. only the CROSSWIND component excites the motion, so orientation alone
   can remove the hazard;
4. amplitude is a SPAN property while contact is a SPACING property, so
   identical weather ranks differently on geometry.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.hazards.galloping import kernels
from hazard_platform.hazards.galloping.config import GallopingHazardModelConfig
from hazard_platform.hazards.galloping.pipeline import GallopingHazardPipeline
from hazard_platform.hazards.galloping.schemas import HAZARD_DAILY_GALLOPING

CELL = "89283082803ffff"

SHAPE = {
    "lift_slope_gain": 6.0,
    "drag_coefficient": 1.0,
    "load_reference": 1.0,
    "thickness_symmetry_scale": 2.0,
}


def _met(
    n_days: int = 120,
    *,
    cell: str = CELL,
    t_mean: float | np.ndarray = -2.0,
    wind: float | np.ndarray = 10.0,
    direction: float | np.ndarray = 0.0,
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
        "temperature_min_c": tm - 3.0,
        "temperature_max_c": tm + 3.0,
        "wind_speed_mps": _arr(wind),
        "wind_direction_deg": _arr(direction),
    })


def _support(
    *,
    cell: str = CELL,
    span_m: float = 300.0,
    sag_fraction: float = 0.03,
    phase_spacing_m: float = 4.0,
    line_bearing_deg: float = 90.0,
    wind_exposure: float = 0.7,
) -> pd.DataFrame:
    return pd.DataFrame([{
        "h3_index_res9": cell,
        "grid_cell_id": "cell-0",
        "h3_res7": "res7",
        "h3_res8": "res8",
        "centroid_lat": 45.0,
        "centroid_lon": -73.0,
        "span_m": span_m,
        "sag_fraction": sag_fraction,
        "phase_spacing_m": phase_spacing_m,
        "line_bearing_deg": line_bearing_deg,
        "wind_exposure": wind_exposure,
    }])


def _ice_gold(met: pd.DataFrame, load: float | np.ndarray = 2.0) -> pd.DataFrame:
    """Minimal stand-in for ``gold.grid_daily_ice``."""
    return pd.DataFrame({
        "h3_index_res9": met["h3_index_res9"].to_numpy(),
        "date": met["date"].to_numpy(),
        "cumulative_icing_exposure_3d": (
            np.full(len(met), load, dtype=np.float64)
            if np.isscalar(load) else np.asarray(load, dtype=np.float64)
        ),
    })


def _run(met: pd.DataFrame, sup: pd.DataFrame | None = None, **kw) -> pd.DataFrame:
    return GallopingHazardPipeline().run(met, sup if sup is not None else _support(), **kw)


@pytest.mark.unit
class TestSchemaAndContract:
    def test_output_matches_registered_schema_exactly(self) -> None:
        met = _met()
        out = _run(met, ice_gold_df=_ice_gold(met))
        assert list(out.columns) == [f.name for f in HAZARD_DAILY_GALLOPING.fields]

    def test_row_count_matches_input(self) -> None:
        met = _met(90)
        assert len(_run(met, ice_gold_df=_ice_gold(met))) == 90

    def test_empty_input_returns_empty_frame(self) -> None:
        assert len(_run(pd.DataFrame())) == 0

    def test_cell_without_support_is_skipped(self) -> None:
        met = _met(30)
        out = _run(met, _support(cell="8928308280bffff"), ice_gold_df=_ice_gold(met))
        assert len(out) == 0

    def test_index_is_bounded(self) -> None:
        met = _met(180, t_mean=-1.0, wind=12.0)
        out = _run(met, ice_gold_df=_ice_gold(met, 2.0))
        assert out["galloping_hazard_index"].between(0.0, 1.0).all()
        assert out["galloping_onset"].between(0.0, 1.0).all()
        assert out["phase_contact_risk"].between(0.0, 1.0).all()


@pytest.mark.unit
class TestIceIsRequired:
    """Galloping is a coincidence hazard: no ice, no galloping."""

    def test_no_ice_gold_means_zero_onset(self) -> None:
        # The ideal wind and the ideal temperature, and still nothing,
        # because a bare conductor is round and aerodynamically stable.
        met = _met(120, t_mean=-1.0, wind=10.0)
        out = _run(met)
        assert (out["ice_load_proxy"] == 0.0).all()
        assert (out["galloping_onset"] == 0.0).all()
        assert (out["galloping_amplitude_m"] == 0.0).all()

    def test_zero_ice_load_in_the_gold_also_means_zero_onset(self) -> None:
        met = _met(60, t_mean=-1.0, wind=10.0)
        out = _run(met, ice_gold_df=_ice_gold(met, 0.0))
        assert (out["galloping_onset"] == 0.0).all()

    def test_a_cell_missing_from_the_ice_gold_gets_no_ice(self) -> None:
        met = pd.concat([_met(40), _met(40, cell="8928308280bffff")], ignore_index=True)
        sup = pd.concat(
            [_support(), _support(cell="8928308280bffff")], ignore_index=True,
        )
        # Only the first cell appears in the ice gold.
        out = _run(met, sup, ice_gold_df=_ice_gold(_met(40), 2.0))
        iced = out[out["h3_index_res9"] == CELL]
        bare = out[out["h3_index_res9"] == "8928308280bffff"]
        assert iced["galloping_onset"].max() > 0.5
        assert (bare["galloping_onset"] == 0.0).all()

    def test_ice_presence_saturates_at_the_reference(self) -> None:
        ref = GallopingHazardModelConfig().ice_shape.ice_presence_reference
        met = _met(30)
        out = _run(met, ice_gold_df=_ice_gold(met, ref * 4.0))
        assert (out["ice_presence"] == 1.0).all()


@pytest.mark.unit
class TestShapeNotMass:
    """The central claim: deposit shape governs, so more ice is not worse."""

    def test_eccentricity_peaks_at_the_glaze_temperature(self) -> None:
        temps = np.array([-25.0, -15.0, -8.0, -1.0, 2.0])
        ecc = kernels.ice_eccentricity(
            temps, np.full(5, 10.0), glaze_temp_c=-1.0, glaze_sigma_c=3.0,
            wind_reference_mps=5.0,
        )
        assert ecc.argmax() == 3
        # Cold rime is essentially a circular section.
        assert ecc[0] < 0.01
        assert ecc[3] > 0.5

    def test_den_hartog_margin_is_negative_only_at_moderate_load(self) -> None:
        ecc = np.full(3, 0.63)
        loads = np.array([0.05, 2.0, 15.0])
        margin = kernels.den_hartog_margin(ecc, loads, **SHAPE)
        # Trace and heavy loads are STABLE; the moderate one is not.
        assert margin[0] > 0.0
        assert margin[1] < 0.0
        assert margin[2] > 0.0

    def test_instability_is_non_monotonic_in_ice_load(self) -> None:
        ecc_scalar = 0.63
        loads = np.linspace(0.05, 20.0, 400)
        margin = kernels.den_hartog_margin(
            np.full_like(loads, ecc_scalar), loads, **SHAPE,
        )
        unstable = kernels.instability(margin, scale=0.4)
        peak = int(unstable.argmax())
        assert 0 < peak < len(loads) - 1
        assert unstable[peak] > unstable[0]
        assert unstable[peak] > unstable[-1]

    def test_pipeline_ranks_a_heavy_rime_load_below_a_light_glaze_one(self) -> None:
        # Same span, same wind. The heavy load is FOUR TIMES the moderate
        # one and scores lower - the ranking the Ice hazard index cannot
        # produce, and the reason this model is not a view over that one.
        met = _met(120, t_mean=-2.0, wind=10.0)
        moderate = _run(met, ice_gold_df=_ice_gold(met, 2.0))
        heavy = _run(met, ice_gold_df=_ice_gold(met, 8.0))
        assert heavy["galloping_onset"].mean() < moderate["galloping_onset"].mean()

    def test_a_cold_rime_event_scores_below_a_wet_glaze_event(self) -> None:
        # Identical ice load, identical wind; only the growth temperature
        # differs, which is what sets the section's asymmetry.
        glaze = _met(120, t_mean=-2.0, wind=10.0)
        rime = _met(120, t_mean=-18.0, wind=10.0)
        g = _run(glaze, ice_gold_df=_ice_gold(glaze, 2.0))
        r = _run(rime, ice_gold_df=_ice_gold(rime, 2.0))
        assert r["galloping_onset"].mean() < 0.2 * g["galloping_onset"].mean()

    def test_near_freezing_support_is_reported(self) -> None:
        met = _met(30, t_mean=0.0)
        out = _run(met, ice_gold_df=_ice_gold(met))
        assert out["near_freezing_support"].max() > 0.9


@pytest.mark.unit
class TestWindWindow:
    """An excitation BAND, not a monotone drive - and a crosswind at that."""

    def test_window_is_exactly_zero_at_zero_crosswind(self) -> None:
        # No crosswind component means no aerodynamic forcing at all. A bare
        # Gaussian lower tail would return ~0.46 here, which would leave a
        # wind blowing straight along the line reading as half-excited.
        w = kernels.galloping_wind_window(
            np.array([0.0]), low_mps=5.0, high_mps=20.0, edge_sigma_mps=4.0,
        )
        assert w[0] == 0.0

    def test_window_rises_monotonically_from_zero_to_the_band(self) -> None:
        u = np.linspace(0.0, 5.0, 40)
        w = kernels.galloping_wind_window(
            u, low_mps=5.0, high_mps=20.0, edge_sigma_mps=4.0,
        )
        assert np.all(np.diff(w) > 0)
        assert w[-1] == pytest.approx(1.0)

    def test_window_is_flat_inside_the_band_and_decays_outside(self) -> None:
        w = kernels.galloping_wind_window(
            np.array([1.0, 5.0, 12.0, 20.0, 30.0]),
            low_mps=5.0, high_mps=20.0, edge_sigma_mps=4.0,
        )
        assert w[1] == pytest.approx(1.0)
        assert w[2] == pytest.approx(1.0)
        assert w[3] == pytest.approx(1.0)
        assert w[0] < 0.3
        assert w[4] < 0.1

    def test_a_gale_is_safer_than_a_moderate_breeze(self) -> None:
        met_band = _met(120, t_mean=-2.0, wind=10.0)
        met_gale = _met(120, t_mean=-2.0, wind=35.0)
        band = _run(met_band, ice_gold_df=_ice_gold(met_band, 2.0))
        gale = _run(met_gale, ice_gold_df=_ice_gold(met_gale, 2.0))
        # Note the gale has a MORE eccentric deposit and a more negative
        # margin; it is the wind window alone that saves it.
        assert gale["ice_eccentricity"].mean() > band["ice_eccentricity"].mean()
        assert gale["den_hartog_margin"].mean() < band["den_hartog_margin"].mean()
        assert gale["galloping_onset"].mean() < 0.01 * band["galloping_onset"].mean()

    def test_calm_is_also_safe(self) -> None:
        met = _met(120, t_mean=-2.0, wind=0.5)
        out = _run(met, ice_gold_df=_ice_gold(met, 2.0))
        assert out["galloping_onset"].max() < 0.05

    def test_only_the_crosswind_component_counts(self) -> None:
        cross = kernels.crosswind_component(
            np.array([10.0]), np.array([0.0]), np.array([90.0]),
        )
        parallel = kernels.crosswind_component(
            np.array([10.0]), np.array([90.0]), np.array([90.0]),
        )
        assert cross[0] == pytest.approx(10.0)
        assert parallel[0] == pytest.approx(0.0, abs=1e-12)

    def test_orientation_alone_changes_the_pipeline_answer(self) -> None:
        # Identical weather and identical geometry; the line is simply
        # turned into the wind.
        met = _met(120, t_mean=-2.0, wind=10.0, direction=0.0)
        ice = _ice_gold(met, 2.0)
        crossed = _run(met, _support(line_bearing_deg=90.0), ice_gold_df=ice)
        aligned = _run(met, _support(line_bearing_deg=0.0), ice_gold_df=ice)
        assert crossed["galloping_onset"].mean() > 0.5
        assert aligned["galloping_onset"].max() < 1e-6

    def test_shelter_reduces_onset_without_eliminating_it(self) -> None:
        met = _met(120, t_mean=-2.0, wind=10.0)
        ice = _ice_gold(met, 2.0)
        exposed = _run(met, _support(wind_exposure=1.0), ice_gold_df=ice)
        sheltered = _run(met, _support(wind_exposure=0.0), ice_gold_df=ice)
        assert sheltered["galloping_onset"].mean() < exposed["galloping_onset"].mean()
        assert sheltered["galloping_onset"].mean() > 0.0


@pytest.mark.unit
class TestGeometryDecidesContact:
    """Amplitude is a span property; contact is a spacing property."""

    def test_amplitude_grows_with_span_and_sag(self) -> None:
        a = kernels.galloping_amplitude(
            np.array([1.0]), np.array([120.0]), np.array([0.02]),
            amplitude_coefficient=0.1, max_amplitude_m=8.0,
        )
        b = kernels.galloping_amplitude(
            np.array([1.0]), np.array([400.0]), np.array([0.02]),
            amplitude_coefficient=0.1, max_amplitude_m=8.0,
        )
        c = kernels.galloping_amplitude(
            np.array([1.0]), np.array([400.0]), np.array([0.05]),
            amplitude_coefficient=0.1, max_amplitude_m=8.0,
        )
        assert a[0] < b[0] < c[0]

    def test_amplitude_is_capped(self) -> None:
        amp = kernels.galloping_amplitude(
            np.array([1.0]), np.array([5000.0]), np.array([0.05]),
            amplitude_coefficient=0.1, max_amplitude_m=8.0,
        )
        assert amp[0] == pytest.approx(8.0)

    def test_amplitude_anchor_is_a_fraction_of_the_static_sag(self) -> None:
        # Observed single-loop galloping is a large fraction of the sag. If
        # this drifts far below, phase_contact_risk pins at zero everywhere
        # and its index weight becomes dead weight.
        cfg = GallopingHazardModelConfig().amplitude
        span, sag_frac = 300.0, 0.03
        amp = kernels.galloping_amplitude(
            np.array([1.0]), np.array([span]), np.array([sag_frac]),
            amplitude_coefficient=cfg.amplitude_coefficient,
            max_amplitude_m=cfg.max_amplitude_m,
        )[0]
        assert 0.3 < amp / (span * sag_frac) < 1.0

    def test_contact_risk_is_a_half_when_amplitude_equals_spacing(self) -> None:
        r = kernels.phase_contact_risk(
            np.array([4.0]), np.array([4.0]), scale_m=0.8,
        )
        assert r[0] == pytest.approx(0.5)

    def test_contact_risk_falls_as_phases_are_spread(self) -> None:
        amp = np.full(3, 4.0)
        r = kernels.phase_contact_risk(
            amp, np.array([2.5, 4.0, 8.0]), scale_m=0.8,
        )
        assert r[0] > r[1] > r[2]

    def test_identical_weather_ranks_differently_on_geometry(self) -> None:
        met = _met(120, t_mean=-2.0, wind=10.0)
        ice = _ice_gold(met, 2.0)
        taut = _run(
            met,
            _support(span_m=120.0, sag_fraction=0.015, phase_spacing_m=7.0),
            ice_gold_df=ice,
        )
        slack = _run(
            met,
            _support(span_m=450.0, sag_fraction=0.045, phase_spacing_m=2.5),
            ice_gold_df=ice,
        )
        # Same instability - it is not a weather difference.
        assert taut["aerodynamic_instability"].mean() == pytest.approx(
            slack["aerodynamic_instability"].mean(),
        )
        assert taut["phase_contact_risk"].mean() < 0.1
        assert slack["phase_contact_risk"].mean() > 0.9
        assert slack["galloping_hazard_index"].mean() > (
            taut["galloping_hazard_index"].mean()
        )

    def test_support_defaults_fill_missing_geometry(self) -> None:
        cfg = GallopingHazardModelConfig()
        met = _met(30)
        sup = _support().drop(
            columns=["span_m", "sag_fraction", "phase_spacing_m",
                     "line_bearing_deg", "wind_exposure"],
        )
        out = _run(met, sup, ice_gold_df=_ice_gold(met))
        assert (out["span_m"] == cfg.amplitude.default_span_m).all()
        assert (out["phase_spacing_m"] == cfg.amplitude.default_phase_spacing_m).all()


@pytest.mark.unit
class TestOnsetAndFavorability:
    """Multiplicative onset, additive favorability - deliberately different."""

    def test_onset_is_multiplicative_so_any_missing_leg_zeroes_it(self) -> None:
        one = np.array([1.0])
        assert kernels.galloping_onset(
            one, one, np.array([0.0]), np.array([0.0]), shelter_weight=0.4,
        )[0] == 0.0
        assert kernels.galloping_onset(
            one, np.array([0.0]), one, np.array([0.0]), shelter_weight=0.4,
        )[0] == 0.0
        assert kernels.galloping_onset(
            np.array([0.0]), one, one, np.array([0.0]), shelter_weight=0.4,
        )[0] == 0.0

    def test_favorability_stays_positive_as_a_near_miss_diagnostic(self) -> None:
        # Perfect wind and perfect instability, no ice: onset is zero but
        # favorability records that two of the three legs were present.
        fav = kernels.galloping_favorability(
            np.array([1.0]), np.array([1.0]), np.array([0.0]),
            w_instability=0.4, w_wind=0.3, w_ice=0.3,
        )
        assert fav[0] == pytest.approx(0.7)

    def test_pipeline_reports_favorability_without_ice(self) -> None:
        met = _met(60, t_mean=-1.0, wind=10.0)
        out = _run(met)
        assert (out["galloping_onset"] == 0.0).all()
        assert out["galloping_favorability"].mean() > 0.0

    def test_episode_count_is_defined_from_the_first_day(self) -> None:
        """No trailing-window blind spot.

        A plain 30-day rolling count is NaN for 29 days, reads as zero
        episodes in the composite, and makes the index STEP UP the day the
        window first fills - an artifact of how much record precedes a day
        rather than of its weather.
        """
        met = _met(120, t_mean=-2.0, wind=10.0)
        out = _run(met, ice_gold_df=_ice_gold(met, 2.0)).sort_values("date")
        assert out["galloping_episode_days_30d"].notna().all()
        # A ramp over the first window, not a step.
        early = out["galloping_episode_days_30d"].to_numpy()[:31]
        assert early[0] == 1.0
        assert np.all(np.diff(early[:30]) == 1.0)
        # And no discontinuity in the index where the window fills.
        jumps = np.abs(np.diff(out["galloping_hazard_index"].to_numpy()))
        assert jumps.max() < 0.02

    def test_partial_episode_count_matches_the_foundation_kernel(self) -> None:
        """Only the spin-up differs; the steady state must agree exactly."""
        from hazard_platform.foundation.temporal.rolling import (
            rolling_exceedance_count,
        )
        rng = np.random.default_rng(7)
        onset = rng.random((3, 90))
        mine = kernels.galloping_episode_days(onset, 30, 0.5)
        ref = rolling_exceedance_count(onset, window=30, threshold=0.5)
        np.testing.assert_array_equal(mine[..., 29:], ref[..., 29:])

    def test_episode_count_tracks_threshold_crossings(self) -> None:
        cfg = GallopingHazardModelConfig().amplitude
        # A month of galloping weather followed by a month of nothing.
        n = 120
        wind = np.full(n, 35.0)
        wind[:30] = 10.0
        met = _met(n, t_mean=-2.0, wind=wind)
        out = _run(met, ice_gold_df=_ice_gold(met, 2.0)).sort_values("date")
        early = out["galloping_episode_days_30d"].iloc[29]
        late = out["galloping_episode_days_30d"].iloc[-1]
        assert early >= cfg.episode_window_days - 1
        assert late == 0


@pytest.mark.unit
class TestWindGoldBranch:
    def test_uses_sustained_speed_not_the_gust(self) -> None:
        met = _met(60, t_mean=-2.0, wind=10.0)
        gold = pd.DataFrame({
            "h3_index_res9": met["h3_index_res9"].to_numpy(),
            "date": met["date"].to_numpy(),
            "wind_speed_terrain_adj_mps": np.full(len(met), 12.0),
            "wind_gust_mps": np.full(len(met), 40.0),
            "wind_direction_deg": np.zeros(len(met)),
        })
        out = _run(met, ice_gold_df=_ice_gold(met), wind_gold_df=gold)
        assert out["wind_speed_mps"].max() == pytest.approx(12.0)

    def test_falls_back_to_met_wind_when_no_gold(self) -> None:
        met = _met(30, wind=7.5)
        out = _run(met, ice_gold_df=_ice_gold(met))
        assert out["wind_speed_mps"].max() == pytest.approx(7.5)

    def test_gold_without_a_speed_column_falls_back(self) -> None:
        met = _met(30, wind=7.5)
        gold = pd.DataFrame({
            "h3_index_res9": met["h3_index_res9"].to_numpy(),
            "date": met["date"].to_numpy(),
            "irrelevant": np.ones(len(met)),
        })
        out = _run(met, ice_gold_df=_ice_gold(met), wind_gold_df=gold)
        assert out["wind_speed_mps"].max() == pytest.approx(7.5)

    def test_ice_gold_without_a_load_column_means_no_ice(self) -> None:
        met = _met(30, t_mean=-2.0, wind=10.0)
        gold = pd.DataFrame({
            "h3_index_res9": met["h3_index_res9"].to_numpy(),
            "date": met["date"].to_numpy(),
            "irrelevant": np.ones(len(met)),
        })
        out = _run(met, ice_gold_df=gold)
        assert (out["galloping_onset"] == 0.0).all()


@pytest.mark.unit
class TestConfigValidation:
    @pytest.mark.parametrize("fn,args,kwargs,match", [
        (kernels.ice_eccentricity,
         (np.array([0.0]), np.array([1.0])),
         {"glaze_temp_c": 0.0, "glaze_sigma_c": 0.0, "wind_reference_mps": 5.0},
         "glaze_sigma_c"),
        (kernels.ice_eccentricity,
         (np.array([0.0]), np.array([1.0])),
         {"glaze_temp_c": 0.0, "glaze_sigma_c": 3.0, "wind_reference_mps": 0.0},
         "wind_reference_mps"),
        (kernels.instability, (np.array([0.0]),), {"scale": 0.0}, "scale"),
        (kernels.galloping_wind_window,
         (np.array([5.0]),),
         {"low_mps": 20.0, "high_mps": 5.0, "edge_sigma_mps": 4.0},
         "low_mps"),
        (kernels.galloping_wind_window,
         (np.array([5.0]),),
         {"low_mps": 5.0, "high_mps": 20.0, "edge_sigma_mps": 0.0},
         "edge_sigma_mps"),
        (kernels.galloping_amplitude,
         (np.array([1.0]), np.array([100.0]), np.array([0.02])),
         {"amplitude_coefficient": 0.0, "max_amplitude_m": 8.0},
         "amplitude_coefficient"),
        (kernels.phase_contact_risk,
         (np.array([1.0]), np.array([4.0])),
         {"scale_m": 0.0},
         "scale_m"),
    ])
    def test_invalid_parameters_raise(self, fn, args, kwargs, match) -> None:
        with pytest.raises(ValueError, match=match):
            fn(*args, **kwargs)

    def test_execution_panel_size_is_floored_at_one(self) -> None:
        with pytest.raises(ValueError):
            GallopingHazardModelConfig(execution={"max_cells_per_panel": 0})
