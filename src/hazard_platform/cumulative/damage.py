"""Damage-accumulation models on top of the cumulative hazard.

Two reliability-engineering classics applied to hazard time series:

- :func:`miner_damage` — Miner's rule for fatigue:
  ``D = Σ_i n_i / N_i`` where ``n_i`` is the number of cycles at stress
  level ``i`` and ``N_i`` is the cycles-to-failure at that level from an
  S-N curve. We map the daily hazard index to an equivalent "cycle at
  stress level H(t)" and use a power-law S-N curve ``N(H) = N0 · H^-b``.
- :func:`corrosion_mass_loss` — ISO-9223-style linear-in-time mass loss
  with an Arrhenius temperature-acceleration factor, integrating the
  hazard index as a corrosion-rate proxy.

Both functions are *per cell* and operate on the same gold frame the
core accumulator does, so a single pass through ``cumulative.apply()``
can decorate every hazard with the right damage model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MinerConfig:
    """Miner's-rule S-N curve parameters."""

    #: Cycles-to-failure at unit stress; bigger means tougher asset.
    N0: float = 1_000.0
    #: S-N curve exponent (Wohler slope). Typical conductors: 3–6.
    b: float = 4.0
    #: Stress floor below which fatigue does not accumulate (endurance limit).
    endurance_limit: float = 0.05


def miner_damage(
    hazard: np.ndarray, *, config: MinerConfig | None = None,
) -> np.ndarray:
    """Per-step Miner damage increment from a daily hazard series.

    For each day with H_t > endurance_limit, the increment is ``1 / N(H_t)``
    where ``N(H_t) = N0 · H_t^-b``. Returns the *cumulative* damage time
    series ``D(t) = Σ_{s≤t} 1/N(H_s)``; failure conventionally at D ≥ 1.
    """
    cfg = config or MinerConfig()
    h = np.asarray(hazard, dtype=np.float64)
    increments = np.zeros_like(h)
    active = h > cfg.endurance_limit
    increments[active] = 1.0 / (cfg.N0 * np.power(h[active], -cfg.b))
    return np.cumsum(increments)


@dataclass(frozen=True)
class CorrosionConfig:
    """Linear-in-time corrosion mass-loss settings."""

    #: Reference corrosion rate (µm / yr) at the reference temperature.
    rate_um_per_year: float = 30.0
    #: Arrhenius pre-factor (dimensionless, scales overall accumulation).
    k: float = 1.0
    #: Activation temperature (°C) — the H-index value at which the rate doubles.
    H_double: float = 0.3


def corrosion_mass_loss(
    hazard: np.ndarray, *, config: CorrosionConfig | None = None,
) -> np.ndarray:
    """Cumulative mass-loss (µm) given a daily corrosion-hazard series.

    Daily increment ``Δm_t = (rate / 365) · k · 2^(H_t / H_double)``; the
    Arrhenius-style doubling captures the strongly nonlinear acceleration
    of corrosion with the H-index (high RH + chloride + temp).
    """
    cfg = config or CorrosionConfig()
    h = np.asarray(hazard, dtype=np.float64)
    daily = (cfg.rate_um_per_year / 365.0) * cfg.k * np.power(2.0, h / cfg.H_double)
    return np.cumsum(daily)


def append_damage(
    gold: pd.DataFrame,
    *,
    hazard_col: str,
    cell_col: str = "h3_index_res9",
    date_col: str = "date",
    miner: MinerConfig | None = None,
    corrosion: CorrosionConfig | None = None,
    kind: str = "miner",
) -> pd.DataFrame:
    """Append a cumulative-damage column to ``gold`` per cell.

    Args:
        kind: ``"miner"`` for fatigue (wind / ice / snow / line_slap) or
            ``"corrosion"`` for ISO-style mass loss. The added column is
            ``{hazard_col}_damage_miner`` or
            ``{hazard_col}_damage_corrosion_um``.
    """
    if kind not in ("miner", "corrosion"):
        raise ValueError(f"kind must be 'miner' or 'corrosion'; got {kind!r}")
    out = gold.copy()
    rows: list[pd.DataFrame] = []
    for _, sub in out.sort_values(date_col).groupby(cell_col, sort=False):
        h = sub[hazard_col].to_numpy(dtype=np.float64)
        sub = sub.copy()
        if kind == "miner":
            sub[f"{hazard_col}_damage_miner"] = miner_damage(h, config=miner)
        else:
            sub[f"{hazard_col}_damage_corrosion_um"] = corrosion_mass_loss(
                h, config=corrosion,
            )
        rows.append(sub)
    return pd.concat(rows, ignore_index=True)
