"""Unit tests for individual shedding support builders.

Each test exercises a single physics kernel with hand-crafted inputs and
checks boundedness, sign, and monotonicity properties.
"""

from __future__ import annotations

import datetime

import numpy as np
import pandas as pd
import pytest

from hazard_platform.features.snow_shedding_support.config import (
    LoadInstabilityConfig, RadiationReleaseConfig, RetentionLossConfig,
    SheddingBaselineConfig, SheddingClippingConfig,
    TemperatureTransitionConfig, WindReleaseConfig,
)
from hazard_platform.features.snow_shedding_support.load_instability_builder import (
    compute_load_instability_support,
)
from hazard_platform.features.snow_shedding_support.radiation_release_builder import (
    compute_radiation_trigger_support, compute_solar_release_support,
    compute_surface_warming_support,
)
from hazard_platform.features.snow_shedding_support.retention_loss_builder import (
    compute_retention_loss_support, compute_snow_wetness_retention,
)
from hazard_platform.features.snow_shedding_support.shedding_baseline_builder import (
    compute_shedding_favorability_baseline,
)
from hazard_platform.features.snow_shedding_support.temperature_transition_builder import (
    compute_above_freezing_transition, compute_freezing_exit,
    compute_temperature_transition, compute_temperature_trigger_support,
)
from hazard_platform.features.snow_shedding_support.wind_release_builder import (
    compute_shedding_wind_support, compute_wind_trigger_support,
)


@pytest.fixture
def clip():
    return SheddingClippingConfig()


def _make_daily(cell: str, temps: list[float]) -> pd.DataFrame:
    start = datetime.date(2021, 1, 1)
    return pd.DataFrame([
        {"h3_index_res9": cell, "date": start + datetime.timedelta(days=i),
         "temperature_mean_c": t}
        for i, t in enumerate(temps)
    ])


# ═══════════════════════════════════════════════════════════════════════════
# Temperature transition
# ═══════════════════════════════════════════════════════════════════════════


class TestTemperatureTransition:
    def test_delta_and_warming_rate(self, clip):
        df = _make_daily("a", [-5.0, -2.0, 1.0, 0.0, -1.0])
        out = compute_temperature_transition(df, TemperatureTransitionConfig(), clip)
        # First day has no previous → delta = 0
        assert out.iloc[0]["delta_t_mean_c"] == pytest.approx(0.0)
        assert out.iloc[1]["delta_t_mean_c"] == pytest.approx(3.0)
        assert out.iloc[2]["delta_t_mean_c"] == pytest.approx(3.0)
        assert out.iloc[3]["delta_t_mean_c"] == pytest.approx(-1.0)

    def test_rapid_warming_flag(self, clip):
        df = _make_daily("a", [0.0, 5.0])
        out = compute_temperature_transition(df, TemperatureTransitionConfig(), clip)
        assert out.iloc[1]["rapid_warming_flag"]

    def test_magnitude_bounded(self, clip):
        df = _make_daily("a", list(np.linspace(-20, 20, 10)))
        out = compute_temperature_transition(df, TemperatureTransitionConfig(), clip)
        assert (out["transition_magnitude"] >= 0).all()
        assert (out["transition_magnitude"] <= 1).all()


class TestAboveFreezing:
    def test_crossing_detected(self):
        df = _make_daily("a", [-3.0, -1.0, 0.5, 2.0, 1.0])
        out = compute_above_freezing_transition(df, TemperatureTransitionConfig())
        assert not out.iloc[0]["crossed_freezing"]  # first day
        assert out.iloc[2]["crossed_freezing"]  # -1 → 0.5 crosses

    def test_margin_nonneg(self):
        df = _make_daily("a", [-10.0, 5.0])
        out = compute_above_freezing_transition(df, TemperatureTransitionConfig())
        assert (out["above_freezing_margin_c"] >= 0).all()
        assert out.iloc[0]["above_freezing_margin_c"] == pytest.approx(0.0)


class TestFreezingExit:
    def test_warming_exit(self, clip):
        df = _make_daily("a", [-5.0, 0.0, 5.0])  # inside-band → outside-warming
        out = compute_freezing_exit(df, TemperatureTransitionConfig(), clip)
        # Band is [-2, 2], day 0 at -5 outside, day 1 at 0 inside, day 2 at 5 exit-warming
        assert out.iloc[2]["exited_wet_snow_band"]
        assert out.iloc[2]["exit_direction"] == "warming"

    def test_support_bounded(self, clip):
        df = _make_daily("a", list(np.linspace(-15, 15, 30)))
        out = compute_freezing_exit(df, TemperatureTransitionConfig(), clip)
        assert (out["wet_band_exit_support"] >= 0).all()
        assert (out["wet_band_exit_support"] <= 1).all()


class TestTemperatureTriggerSupport:
    def test_bounded(self, clip):
        df = _make_daily("a", [-5.0, -1.0, 1.0, 3.0, 5.0])
        cfg = TemperatureTransitionConfig()
        tt = compute_temperature_transition(df, cfg, clip)
        af = compute_above_freezing_transition(df, cfg)
        fe = compute_freezing_exit(df, cfg, clip)
        trig = compute_temperature_trigger_support(tt, af, fe, cfg, clip)
        assert (trig["temperature_trigger_support"] >= 0).all()
        assert (trig["temperature_trigger_support"] <= 1).all()


# ═══════════════════════════════════════════════════════════════════════════
# Radiation
# ═══════════════════════════════════════════════════════════════════════════


class TestRadiationSupports:
    def _rad_df(self, cell, values):
        start = datetime.date(2021, 6, 1)
        return pd.DataFrame([
            {"h3_index_res9": cell, "date": start + datetime.timedelta(days=i),
             "radiation_wm2": v} for i, v in enumerate(values)
        ])

    def _temp_df(self, cell, values):
        start = datetime.date(2021, 6, 1)
        return pd.DataFrame([
            {"h3_index_res9": cell, "date": start + datetime.timedelta(days=i),
             "temperature_mean_c": t} for i, t in enumerate(values)
        ])

    def test_surface_warming_bounded(self, clip):
        r = self._rad_df("a", [50, 150, 250, 450, 600])
        t = self._temp_df("a", [0, 5, 10, 15, 20])
        out = compute_surface_warming_support(r, t, RadiationReleaseConfig(), clip)
        assert (out["surface_warming_support"] >= 0).all()
        assert (out["surface_warming_support"] <= 1).all()

    def test_cold_gate_suppresses_support(self, clip):
        r = self._rad_df("a", [400])
        t_cold = self._temp_df("a", [-15.0])
        t_warm = self._temp_df("a", [15.0])
        cold = compute_surface_warming_support(r, t_cold, RadiationReleaseConfig(), clip)
        warm = compute_surface_warming_support(r, t_warm, RadiationReleaseConfig(), clip)
        assert warm["surface_warming_support"].iloc[0] > cold["surface_warming_support"].iloc[0]

    def test_solar_release_bounded(self, clip):
        r = self._rad_df("a", [400, 400, 400])
        t = self._temp_df("a", [-5, 0, 5])
        sw = compute_surface_warming_support(r, t, RadiationReleaseConfig(), clip)
        af = compute_above_freezing_transition(t, TemperatureTransitionConfig())
        sr = compute_solar_release_support(sw, af, clip)
        assert (sr["solar_release_support"] >= 0).all()
        assert (sr["solar_release_support"] <= 1).all()

    def test_radiation_trigger_bounded(self, clip):
        r = self._rad_df("a", [400, 400])
        t = self._temp_df("a", [0, 5])
        sw = compute_surface_warming_support(r, t, RadiationReleaseConfig(), clip)
        af = compute_above_freezing_transition(t, TemperatureTransitionConfig())
        sr = compute_solar_release_support(sw, af, clip)
        trig = compute_radiation_trigger_support(sw, sr, clip)
        assert (trig["radiation_trigger_support"] >= 0).all()
        assert (trig["radiation_trigger_support"] <= 1).all()


# ═══════════════════════════════════════════════════════════════════════════
# Wind
# ═══════════════════════════════════════════════════════════════════════════


class TestWindSupports:
    def _wind_df(self, cell, values):
        start = datetime.date(2021, 1, 1)
        return pd.DataFrame([
            {"h3_index_res9": cell, "date": start + datetime.timedelta(days=i),
             "wind_speed_mps": v} for i, v in enumerate(values)
        ])

    def _gust_df(self, cell, gust=1.4):
        return pd.DataFrame([{"h3_index_res9": cell, "gust_factor": gust}])

    def test_bounded_and_monotonic(self, clip):
        wind = self._wind_df("a", [1, 5, 10, 20, 30])
        gust = self._gust_df("a")
        out = compute_shedding_wind_support(wind, gust, WindReleaseConfig(), clip)
        sup = out["shedding_wind_support"].values
        assert (sup >= 0).all()
        assert (sup <= 1).all()
        # Monotonic non-decreasing in wind speed
        assert np.all(np.diff(sup) >= 0)

    def test_threshold_suppresses_low_wind(self, clip):
        wind = self._wind_df("a", [0.5, 2.0, 3.0])
        gust = self._gust_df("a")
        out = compute_shedding_wind_support(wind, gust, WindReleaseConfig(), clip)
        assert (out["shedding_wind_support"] == 0.0).all()

    def test_missing_gust_uses_default(self, clip):
        wind = self._wind_df("a", [10.0])
        # Empty gust factor DF should fall back to default
        out = compute_shedding_wind_support(wind, pd.DataFrame(),
                                            WindReleaseConfig(), clip)
        assert len(out) == 1

    def test_wind_trigger_pass_through(self, clip):
        wind = self._wind_df("a", [10.0])
        gust = self._gust_df("a")
        sw = compute_shedding_wind_support(wind, gust, WindReleaseConfig(), clip)
        tw = compute_wind_trigger_support(sw, clip)
        assert tw["wind_trigger_support"].iloc[0] == pytest.approx(
            sw["shedding_wind_support"].iloc[0])


# ═══════════════════════════════════════════════════════════════════════════
# Load instability
# ═══════════════════════════════════════════════════════════════════════════


class TestLoadInstability:
    def _make(self, cell, loads, baselines, pers):
        start = datetime.date(2021, 1, 1)
        rsb = pd.DataFrame([
            {"h3_index_res9": cell, "date": start + datetime.timedelta(days=i),
             "radial_snow_baseline": b, "antecedent_persistence_days": p}
            for i, (b, p) in enumerate(zip(baselines, pers))
        ])
        asl = pd.DataFrame([
            {"h3_index_res9": cell, "date": start + datetime.timedelta(days=i),
             "antecedent_snow_load_kg_m2": l, "antecedent_persistence_days": p}
            for i, (l, p) in enumerate(zip(loads, pers))
        ])
        return rsb, asl

    def test_bounded(self, clip):
        rsb, asl = self._make("a", [0.0, 10.0, 30.0], [0.0, 0.4, 0.9], [0, 5, 14])
        out = compute_load_instability_support(rsb, asl, LoadInstabilityConfig(), clip)
        v = out["load_instability_support"]
        assert (v >= 0).all() and (v <= 1).all()

    def test_higher_load_higher_instability(self, clip):
        rsb, asl = self._make("a", [0.0, 30.0], [0.1, 0.9], [0, 10])
        out = compute_load_instability_support(rsb, asl, LoadInstabilityConfig(), clip)
        assert (out["load_instability_support"].iloc[1]
                > out["load_instability_support"].iloc[0])

    def _temps(self, cell, values):
        start = datetime.date(2021, 1, 1)
        return pd.DataFrame([
            {"h3_index_res9": cell,
             "date": start + datetime.timedelta(days=i),
             "temperature_max_c": v}
            for i, v in enumerate(values)
        ])

    def test_a_cold_well_bonded_sleeve_is_stable_however_heavy(self, clip):
        """THE NAMING DEFECT, pinned.

        This quantity was ``w_state*baseline + w_load*load +
        w_pers*persistence`` - three measures of how much snow is up there
        and how long, and none of whether it is prone to let go. So the
        most STABLE configuration there is, a heavy sleeve frozen hard on
        for a fortnight, scored the MAXIMUM instability. Measured on the
        conformance regimes it inverted the claim it most needed to serve,
        0.372 against 0.617 for a conductor that never warms.
        """
        rsb, asl = self._make("a", [40.0, 40.0], [0.9, 0.9], [14, 14])
        out = compute_load_instability_support(
            rsb, asl, LoadInstabilityConfig(), clip,
            max_temperature=self._temps("a", [-8.0, -20.0]),
        )
        assert (out["load_instability_support"] == 0.0).all()

    def test_a_warm_loaded_sleeve_is_unstable(self, clip):
        rsb, asl = self._make("a", [40.0], [0.9], [0])
        out = compute_load_instability_support(
            rsb, asl, LoadInstabilityConfig(), clip,
            max_temperature=self._temps("a", [1.0]),
        )
        assert out["load_instability_support"].iloc[0] > 0.0

    def test_no_load_means_no_instability_however_warm(self, clip):
        """The second sign error, found by measuring the first fix.

        With the bond correction in but ``state_weight`` still at 0.35, the
        snow-FREE regime came out the MOST unstable of three - 0.112
        against a loaded one's 0.035 - because ``radial_snow_baseline`` is
        the snow hazard's favourability, not a load on this conductor, and
        reads 0.225 with nothing on the line. A hazard index has no place
        in a force balance.
        """
        rsb, asl = self._make("a", [0.0], [0.9], [0])
        out = compute_load_instability_support(
            rsb, asl, LoadInstabilityConfig(), clip,
            max_temperature=self._temps("a", [10.0]),
        )
        assert out["load_instability_support"].iloc[0] == 0.0

    def test_sintering_makes_an_older_sleeve_more_stable(self, clip):
        """The sign of persistence is REVERSED, not merely removed.

        Snow sinters: a deposit that has sat through a fortnight has
        bonded, settled and refrozen into something harder to dislodge.
        The old term made it easier.
        """
        rsb, asl = self._make("a", [40.0, 40.0], [0.9, 0.9], [0, 14])
        out = compute_load_instability_support(
            rsb, asl, LoadInstabilityConfig(), clip,
            max_temperature=self._temps("a", [1.0, 1.0]),
        )
        fresh, aged = out["load_instability_support"]
        assert aged < fresh

    def test_age_never_makes_a_sleeve_perfectly_safe(self, clip):
        """``sinter_floor``: the damping is bounded away from zero."""
        rsb, asl = self._make("a", [40.0], [0.9], [14])
        out = compute_load_instability_support(
            rsb, asl, LoadInstabilityConfig(sinter_strength=1.0), clip,
            max_temperature=self._temps("a", [5.0]),
        )
        assert out["load_instability_support"].iloc[0] > 0.0

    def test_it_rises_with_temperature_through_the_bond_band(self, clip):
        rsb, asl = self._make("a", [40.0] * 4, [0.9] * 4, [0] * 4)
        out = compute_load_instability_support(
            rsb, asl, LoadInstabilityConfig(), clip,
            max_temperature=self._temps("a", [-4.0, -2.0, -1.0, 0.0]),
        )
        v = out["load_instability_support"].to_numpy()
        assert v[0] == 0.0 and v[1] == 0.0
        assert v[2] > 0.0
        assert v[3] > v[2]

    def test_omitting_the_temperature_warns_rather_than_defaulting(
        self, clip, caplog,
    ) -> None:
        """A silent fallback would reinstate the defect without saying so."""
        import logging

        rsb, asl = self._make("a", [40.0], [0.9], [14])
        with caplog.at_level(logging.WARNING):
            compute_load_instability_support(
                rsb, asl, LoadInstabilityConfig(), clip,
            )
        assert any("bond weakness" in r.message for r in caplog.records)


# ═══════════════════════════════════════════════════════════════════════════
# Retention loss
# ═══════════════════════════════════════════════════════════════════════════


class TestRetentionLoss:
    def _row(self, cell, date, **kw):
        return {"h3_index_res9": cell, "date": date, **kw}

    def test_bounded(self, clip):
        start = datetime.date(2021, 1, 1)
        tt = pd.DataFrame([self._row("a", start,
                                     temperature_trigger_support=0.5)])
        rt = pd.DataFrame([self._row("a", start,
                                     radiation_trigger_support=0.5)])
        hum = pd.DataFrame([self._row("a", start,
                                       relative_humidity_mean_pct=60.0)])
        out = compute_retention_loss_support(tt, rt, hum,
                                             RetentionLossConfig(), clip)
        v = out["retention_loss_support"].iloc[0]
        assert 0 <= v <= 1

    def test_humidity_dependence(self, clip):
        start = datetime.date(2021, 1, 1)
        tt = pd.DataFrame([self._row("a", start,
                                     temperature_trigger_support=0.3)])
        rt = pd.DataFrame([self._row("a", start,
                                     radiation_trigger_support=0.3)])
        wet = pd.DataFrame([self._row("a", start,
                                       relative_humidity_mean_pct=95.0)])
        dry = pd.DataFrame([self._row("a", start,
                                       relative_humidity_mean_pct=30.0)])
        out_wet = compute_retention_loss_support(tt, rt, wet,
                                                 RetentionLossConfig(), clip)
        out_dry = compute_retention_loss_support(tt, rt, dry,
                                                 RetentionLossConfig(), clip)
        # Dry → higher retention-loss signal
        assert out_dry["retention_loss_support"].iloc[0] > out_wet["retention_loss_support"].iloc[0]

    def test_wetness_retention_bounded(self, clip):
        start = datetime.date(2021, 1, 1)
        rows = [
            self._row("a", start + datetime.timedelta(days=i),
                       relative_humidity_mean_pct=rh,
                       temperature_mean_c=t)
            for i, (rh, t) in enumerate([(40, -10), (80, 0), (95, 5)])
        ]
        hum_df = pd.DataFrame([
            {k: v for k, v in r.items() if k != "temperature_mean_c"}
            for r in rows
        ])
        temp_df = pd.DataFrame([
            {k: v for k, v in r.items() if k != "relative_humidity_mean_pct"}
            for r in rows
        ])
        out = compute_snow_wetness_retention(hum_df, temp_df,
                                              RetentionLossConfig(), clip)
        v = out["snow_wetness_retention"]
        assert (v >= 0).all() and (v <= 1).all()


# ═══════════════════════════════════════════════════════════════════════════
# Shedding favorability baseline
# ═══════════════════════════════════════════════════════════════════════════


class TestSheddingBaseline:
    def _make_supports(self, values_per_col):
        start = datetime.date(2021, 1, 1)
        dates = [start + datetime.timedelta(days=i) for i in range(3)]

        def _frame(col, vals):
            return pd.DataFrame([
                {"h3_index_res9": "a", "date": d, col: v}
                for d, v in zip(dates, vals)
            ])
        return (
            _frame("temperature_trigger_support", values_per_col["t"]),
            _frame("radiation_trigger_support", values_per_col["r"]),
            _frame("wind_trigger_support", values_per_col["w"]),
            _frame("load_instability_support", values_per_col["l"]),
            _frame("retention_loss_support", values_per_col["ret"]),
        )

    def test_bounded(self, clip):
        tt, rt, wt, li, rl = self._make_supports({
            "t": [0.1, 0.5, 0.9], "r": [0.0, 0.4, 0.8],
            "w": [0.2, 0.5, 0.7], "l": [0.3, 0.5, 0.6], "ret": [0.0, 0.4, 0.9],
        })
        out = compute_shedding_favorability_baseline(
            tt, rt, wt, li, rl, SheddingBaselineConfig(), clip,
        )
        v = out["shedding_favorability_baseline"]
        assert (v >= 0).all() and (v <= 1).all()

    def test_monotonic_in_inputs(self, clip):
        tt, rt, wt, li, rl = self._make_supports({
            "t": [0.1, 0.5, 0.9], "r": [0.1, 0.5, 0.9],
            "w": [0.1, 0.5, 0.9], "l": [0.1, 0.5, 0.9], "ret": [0.1, 0.5, 0.9],
        })
        out = compute_shedding_favorability_baseline(
            tt, rt, wt, li, rl, SheddingBaselineConfig(), clip,
        )
        vals = out["shedding_favorability_baseline"].values
        assert np.all(np.diff(vals) > 0)


class TestTheTwoBaselinesAgree:
    """One quantity, two sets of weights, and only one of them runs.

    ``features.snow_shedding_support`` computes the shedding favorability
    baseline, and ``hazards.snow_shedding.shedding_baseline`` holds a
    SECOND copy of the same five weights for a recompute path whose
    ``recompute`` flag defaults to False. So the hazard layer passes the
    feature layer's value straight through and its own weights never run.

    That cost a commit: the weights and the squash were corrected in the
    hazard-layer copy, the conformance ratios came out BYTE-IDENTICAL
    before and after, and the change was inert. Two sets of weights for
    one quantity is how one of them silently stops mattering, so they are
    pinned equal here.
    """

    def test_the_weights_match(self):
        from hazard_platform.features.snow_shedding_support.config import (
            SheddingBaselineConfig as FeatureCfg,
        )
        from hazard_platform.hazards.snow_shedding.config import (
            SheddingBaselineConfig as HazardCfg,
        )

        f, h = FeatureCfg(), HazardCfg()
        assert f.w_temperature_trigger == pytest.approx(h.a1_temperature)
        assert f.w_radiation_trigger == pytest.approx(h.a2_radiation)
        assert f.w_wind_trigger == pytest.approx(h.a3_wind)
        assert f.w_load_instability == pytest.approx(h.a4_load_instability)
        assert f.w_retention_loss == pytest.approx(h.a5_retention_loss)

    def test_the_hazard_layer_still_passes_through_by_default(self):
        """If this flips, the hazard-layer weights become the live ones and
        the equality above stops being a formality."""
        from hazard_platform.hazards.snow_shedding.config import (
            SheddingBaselineConfig as HazardCfg,
        )

        assert HazardCfg().recompute is False

    def test_the_live_baseline_has_no_floor(self, clip):
        """Zero forcing must give exactly zero favorability.

        The live form ended in ``sigma(5*(z - 0.5))``, which is 0.0759 at
        z=0 - a bare conductor with no trigger of any kind reading 7.6 %.
        The squash was removed from the hazard layer's copy first, where it
        never ran.
        """
        from hazard_platform.features.snow_shedding_support.config import (
            SheddingBaselineConfig as FeatureCfg,
        )
        from hazard_platform.features.snow_shedding_support.shedding_baseline_builder import (
            compute_shedding_favorability_baseline,
        )

        start = datetime.date(2021, 1, 1)
        def one(**kw):
            return pd.DataFrame([{"h3_index_res9": "a", "date": start, **kw}])

        out = compute_shedding_favorability_baseline(
            one(temperature_trigger_support=0.0),
            one(radiation_trigger_support=0.0),
            one(wind_trigger_support=0.0),
            one(load_instability_support=0.0),
            one(retention_loss_support=0.0),
            FeatureCfg(), clip,
        )
        assert out["shedding_favorability_baseline"].iloc[0] == 0.0
