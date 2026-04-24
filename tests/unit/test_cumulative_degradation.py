"""Tests for the Cumulative Degradation Framework."""

from __future__ import annotations

import datetime

import numpy as np
import pandas as pd
import pytest

from hazard_platform.features.cumulative_degradation import kernels
from hazard_platform.features.cumulative_degradation.config import (
    CumulativeDegradationConfig,
)
from hazard_platform.features.cumulative_degradation.pipeline import (
    CumulativeDegradationPipeline,
)


# ═══════════════════════════════════════════════════════════════════════════
# A. Corrosion kernels
# ═══════════════════════════════════════════════════════════════════════════


class TestCorrosionKernels:
    def test_first_year_rate_positive(self):
        rate = kernels.corrosion_first_year_rate(
            np.array([0.5]), np.array([0.3]), np.array([0.1]),
            np.array([0.2]), np.array([15.0]),
        )
        assert rate[0] > 0

    def test_higher_tow_higher_rate(self):
        low = kernels.corrosion_first_year_rate(
            np.array([0.2]), np.array([0.3]), np.array([0.1]),
            np.array([0.2]), np.array([15.0]),
        )
        high = kernels.corrosion_first_year_rate(
            np.array([0.8]), np.array([0.3]), np.array([0.1]),
            np.array([0.2]), np.array([15.0]),
        )
        assert high[0] > low[0]

    def test_marine_amplifies(self):
        inland = kernels.corrosion_first_year_rate(
            np.array([0.5]), np.array([0.3]), np.array([0.1]),
            np.array([0.0]), np.array([15.0]),
        )
        coastal = kernels.corrosion_first_year_rate(
            np.array([0.5]), np.array([0.3]), np.array([0.1]),
            np.array([1.0]), np.array([15.0]),
        )
        assert coastal[0] > inland[0]

    def test_cumulative_loss_increases_with_age(self):
        rate = np.array([20.0])
        d5 = kernels.corrosion_cumulative_loss(rate, np.array([5.0]))
        d20 = kernels.corrosion_cumulative_loss(rate, np.array([20.0]))
        assert d20[0] > d5[0]

    def test_power_law_sublinear(self):
        rate = np.array([20.0])
        d10 = kernels.corrosion_cumulative_loss(rate, np.array([10.0]))
        d20 = kernels.corrosion_cumulative_loss(rate, np.array([20.0]))
        # n=0.65 means sublinear: doubling time should less than double loss
        assert d20[0] < 2 * d10[0]


# ═══════════════════════════════════════════════════════════════════════════
# B. Wood decay kernels
# ═══════════════════════════════════════════════════════════════════════════


class TestWoodDecayKernels:
    def test_moisture_peaks_at_optimal(self):
        sats = np.array([0.1, 0.4, 0.6, 0.8, 1.0])
        f = kernels.wood_moisture_factor(sats, optimal=0.6)
        assert f[2] == max(f)  # peak at 0.6

    def test_temperature_zero_below_floor(self):
        f = kernels.wood_temperature_factor(np.array([3.0, 6.0, 28.0]),
                                            floor=5.0)
        assert f[0] == 0.0  # below floor
        assert f[2] > f[1]  # 28°C > 6°C

    def test_preservative_depletes_over_time(self):
        young = kernels.wood_preservative_factor(np.array([5.0]))
        old = kernels.wood_preservative_factor(np.array([40.0]))
        assert old[0] > young[0]  # more decay when preservative depleted

    def test_daily_rate_nonnegative(self):
        rate = kernels.wood_daily_decay_rate(
            np.array([0.6]), np.array([25.0]), np.array([30.0]),
        )
        assert rate[0] >= 0

    def test_shell_loss_monotonic(self):
        rates = np.full(100, 3.0)
        cum = kernels.wood_cumulative_shell_loss(rates)
        assert np.all(np.diff(cum) >= 0)

    def test_remaining_shell_decreases(self):
        cum = np.array([0.0, 10.0, 30.0, 60.0])
        shell = kernels.wood_remaining_shell(cum, original_diameter_mm=240)
        assert shell[0] > shell[-1]
        assert shell[-1] >= 0  # floored at 0


# ═══════════════════════════════════════════════════════════════════════════
# C. Thermal aging kernels
# ═══════════════════════════════════════════════════════════════════════════


class TestThermalAgingKernels:
    def test_annealing_zero_below_onset(self):
        d = kernels.annealing_daily_damage(np.array([80.0]), onset_c=90.0)
        assert d[0] == 0.0

    def test_annealing_positive_above_onset(self):
        d = kernels.annealing_daily_damage(np.array([100.0]), onset_c=90.0)
        assert d[0] > 0

    def test_annealing_capped(self):
        d = kernels.annealing_daily_damage(np.full(100000, 120.0))
        cum = kernels.cumulative_annealing_loss(d, max_loss_pct=30.0)
        assert cum[-1] == 30.0

    def test_fatigue_increases_with_diurnal_range(self):
        low = kernels.connector_fatigue_daily(np.array([10.0]))
        high = kernels.connector_fatigue_daily(np.array([30.0]))
        assert high[0] > low[0]

    def test_combined_loss_bounded(self):
        loss = kernels.thermal_combined_capacity_loss(
            np.array([30.0]), np.array([1.0]),
        )
        assert 0 <= loss[0] <= 1


# ═══════════════════════════════════════════════════════════════════════════
# D. Shared probabilistic kernels
# ═══════════════════════════════════════════════════════════════════════════


class TestProbabilisticKernels:
    def test_remaining_life_positive(self):
        rl = kernels.remaining_life_deterministic(
            current_damage=100.0, current_rate=10.0, threshold=300.0,
        )
        assert rl == pytest.approx(20.0)

    def test_remaining_life_zero_at_threshold(self):
        rl = kernels.remaining_life_deterministic(300.0, 10.0, 300.0)
        assert rl == 0.0

    def test_probabilistic_returns_distribution(self):
        rl = kernels.remaining_life_probabilistic(
            100.0, 10.0, 0.25, 300.0, n_samples=200,
        )
        assert "p50" in rl
        assert rl["p50"] > 0
        assert rl["p10"] < rl["p90"]

    def test_exceedance_probability_bounded(self):
        p = kernels.threshold_exceedance_probability(
            100.0, 10.0, 0.25, 300.0, horizon_years=20.0,
        )
        assert 0 <= p <= 1

    def test_exceedance_increases_with_horizon(self):
        p5 = kernels.threshold_exceedance_probability(
            100.0, 10.0, 0.25, 300.0, 5.0)
        p25 = kernels.threshold_exceedance_probability(
            100.0, 10.0, 0.25, 300.0, 25.0)
        assert p25 >= p5

    def test_inspection_priority_bounded(self):
        p = kernels.inspection_priority(0.5, 0.5, 0.5, 0.5)
        assert 0 <= p <= 1


# ═══════════════════════════════════════════════════════════════════════════
# E. Pipeline integration
# ═══════════════════════════════════════════════════════════════════════════


@pytest.fixture
def grid():
    return pd.DataFrame({
        "h3_index_res9": ["cell_a", "cell_b"],
        "age_years": [25.0, 10.0],
    })


@pytest.fixture
def corrosion_data():
    dates = pd.date_range("2021-01-01", periods=30, freq="D")
    rng = np.random.default_rng(42)
    rows = []
    for cell in ["cell_a", "cell_b"]:
        for d in dates:
            rows.append({
                "h3_index_res9": cell, "date": d.date(),
                "time_of_wetness": rng.uniform(0.3, 0.8),
                "chloride_loading": rng.uniform(0.1, 0.6),
                "sulfur_loading": rng.uniform(0.05, 0.3),
                "marine_exposure": 0.3 if cell == "cell_a" else 0.05,
                "temperature_mean_c": rng.uniform(5, 25),
            })
    return pd.DataFrame(rows)


@pytest.fixture
def soil_data():
    dates = pd.date_range("2021-01-01", periods=30, freq="D")
    rng = np.random.default_rng(42)
    rows = []
    for cell in ["cell_a", "cell_b"]:
        for d in dates:
            rows.append({
                "h3_index_res9": cell, "date": d.date(),
                "saturation_ratio": rng.uniform(0.2, 0.9),
                "temperature_mean_c": rng.uniform(5, 30),
            })
    return pd.DataFrame(rows)


@pytest.fixture
def thermal_data():
    dates = pd.date_range("2021-06-01", periods=30, freq="D")
    rng = np.random.default_rng(42)
    rows = []
    for cell in ["cell_a", "cell_b"]:
        for d in dates:
            t_min = rng.uniform(15, 25)
            t_max = t_min + rng.uniform(8, 20)
            rows.append({
                "h3_index_res9": cell, "date": d.date(),
                "temperature_min_c": round(t_min, 1),
                "temperature_max_c": round(t_max, 1),
            })
    return pd.DataFrame(rows)


class TestCorrosionPipeline:
    def test_produces_output(self, corrosion_data, grid):
        pipe = CumulativeDegradationPipeline()
        out = pipe.run_corrosion(corrosion_data, grid)
        assert len(out) == 60  # 2 cells × 30 days
        assert "corrosion_daily_rate_um_yr" in out.columns
        assert "corrosion_cumulative_um" in out.columns
        assert "corrosion_remaining_life_p50" in out.columns
        assert "corrosion_fail_prob_10y" in out.columns
        assert "corrosion_inspection_priority" in out.columns

    def test_cumulative_increases(self, corrosion_data, grid):
        pipe = CumulativeDegradationPipeline()
        out = pipe.run_corrosion(corrosion_data, grid)
        cell_a = out[out["h3_index_res9"] == "cell_a"].sort_values("date")
        cum = cell_a["corrosion_cumulative_um"].values
        assert cum[-1] >= cum[0]

    def test_coastal_cell_degrades_faster(self, corrosion_data, grid):
        pipe = CumulativeDegradationPipeline()
        out = pipe.run_corrosion(corrosion_data, grid)
        a_rate = out[out["h3_index_res9"] == "cell_a"]["corrosion_daily_rate_um_yr"].mean()
        b_rate = out[out["h3_index_res9"] == "cell_b"]["corrosion_daily_rate_um_yr"].mean()
        assert a_rate > b_rate  # cell_a has marine_exposure=0.3


class TestWoodDecayPipeline:
    def test_produces_output(self, soil_data, grid):
        pipe = CumulativeDegradationPipeline()
        out = pipe.run_wood_decay(soil_data, grid)
        assert len(out) == 60
        assert "decay_daily_rate_mm_yr" in out.columns
        assert "decay_cumulative_mm" in out.columns
        assert "remaining_shell_mm" in out.columns
        assert "decay_remaining_life_p50" in out.columns
        assert "decay_inspection_priority" in out.columns

    def test_older_pole_more_damage(self, soil_data, grid):
        pipe = CumulativeDegradationPipeline()
        out = pipe.run_wood_decay(soil_data, grid)
        # cell_a is 25 years old, cell_b is 10 — cell_a should have more damage
        a_loss = out[out["h3_index_res9"] == "cell_a"]["decay_cumulative_mm"].iloc[-1]
        b_loss = out[out["h3_index_res9"] == "cell_b"]["decay_cumulative_mm"].iloc[-1]
        assert a_loss > b_loss


class TestThermalPipeline:
    def test_produces_output(self, thermal_data, grid):
        pipe = CumulativeDegradationPipeline()
        out = pipe.run_thermal(thermal_data, grid)
        assert len(out) == 60
        assert "annealing_strength_loss_pct" in out.columns
        assert "fatigue_damage_index" in out.columns
        assert "thermal_capacity_loss_frac" in out.columns
        assert "thermal_remaining_life_p50" in out.columns
        assert "thermal_inspection_priority" in out.columns

    def test_capacity_loss_bounded(self, thermal_data, grid):
        pipe = CumulativeDegradationPipeline()
        out = pipe.run_thermal(thermal_data, grid)
        assert (out["thermal_capacity_loss_frac"] >= 0).all()
        assert (out["thermal_capacity_loss_frac"] <= 1).all()

    def test_fatigue_monotonic(self, thermal_data, grid):
        pipe = CumulativeDegradationPipeline()
        out = pipe.run_thermal(thermal_data, grid)
        for cell, g in out.sort_values(["h3_index_res9", "date"]).groupby("h3_index_res9"):
            f = g["fatigue_damage_index"].values
            assert np.all(np.diff(f) >= -1e-9)
