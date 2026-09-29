"""Tests for the damage-accumulation models."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.cumulative import (
    CorrosionConfig, MinerConfig, append_damage,
    corrosion_mass_loss, miner_damage,
)


@pytest.mark.unit
def test_miner_damage_is_monotonically_nondecreasing() -> None:
    h = np.random.default_rng(0).uniform(0.0, 1.0, size=100)
    D = miner_damage(h)
    assert np.all(np.diff(D) >= -1e-12)


@pytest.mark.unit
def test_miner_below_endurance_limit_does_not_accumulate() -> None:
    h = np.full(20, 0.01)  # below default endurance limit 0.05
    D = miner_damage(h)
    np.testing.assert_array_equal(D, np.zeros_like(h))


@pytest.mark.unit
def test_miner_higher_stress_accumulates_faster() -> None:
    lo = miner_damage(np.full(50, 0.2))
    hi = miner_damage(np.full(50, 0.8))
    assert hi[-1] > lo[-1] * 10  # b=4 power -> ~256x


@pytest.mark.unit
def test_corrosion_mass_loss_is_strictly_positive_when_h_positive() -> None:
    h = np.full(365, 0.3)  # one year at moderate hazard
    m = corrosion_mass_loss(h)
    assert m[-1] > 0
    assert np.all(np.diff(m) > 0)


@pytest.mark.unit
def test_corrosion_arrhenius_doubling() -> None:
    """At H = H_double the daily rate is double the baseline (H=0)."""
    cfg = CorrosionConfig(H_double=0.3)
    base = corrosion_mass_loss(np.zeros(1), config=cfg)[0]
    doubled = corrosion_mass_loss(np.array([cfg.H_double]), config=cfg)[0]
    assert doubled == pytest.approx(2 * base)


@pytest.mark.unit
def test_append_damage_picks_correct_column_name() -> None:
    df = pd.DataFrame(
        {
            "h3_index_res9": ["a"] * 5,
            "date": pd.date_range("2020-01-01", periods=5, freq="D"),
            "wind_index": [0.5] * 5,
        }
    )
    miner_out = append_damage(df, hazard_col="wind_index", kind="miner")
    assert "wind_index_damage_miner" in miner_out.columns
    corr_out = append_damage(df, hazard_col="wind_index", kind="corrosion")
    assert "wind_index_damage_corrosion_um" in corr_out.columns


@pytest.mark.unit
def test_append_damage_rejects_unknown_kind() -> None:
    df = pd.DataFrame({"h3_index_res9": ["a"], "date": [pd.Timestamp("2020-01-01")],
                       "H": [0.5]})
    with pytest.raises(ValueError, match="kind must be"):
        append_damage(df, hazard_col="H", kind="bogus")
