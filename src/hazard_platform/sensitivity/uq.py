"""Monte-Carlo uncertainty quantification harness.

Samples each parameter from a parametric distribution centred on its
baseline (Gaussian by default, with std = ``sigma_frac`` × baseline,
truncated to ``[low, high]``), runs the hazard pipeline, and aggregates
the output across the cell-day grid to a single scalar per sample.

The resulting array of N samples drives:

- The hazard's **output distribution** (violin / histogram).
- A simple **variance-share decomposition** that ranks parameters by how
  much output variance they alone explain when held constant in the
  sample (a one-at-a-time variance reduction; cheap, not a Sobol total
  index but useful at-a-glance).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from hazard_platform.sensitivity.drivers import (
    HazardRunner,
    _aggregate,
)
from hazard_platform.sensitivity.parameters import (
    HazardParameterManifest,
)

logger = logging.getLogger(__name__)


@dataclass
class UQConfig:
    """Monte-Carlo settings."""

    n_samples: int = 50
    sigma_frac: float = 0.10
    seed: int = 7


def _draw_multiplier(rng: np.random.Generator, sigma_frac: float) -> float:
    """Draw a multiplicative perturbation factor around 1.0.

    Using a Gaussian-on-the-log so a sigma_frac of 0.10 means roughly
    ±10 % around baseline while staying strictly positive.
    """
    return float(np.exp(rng.normal(loc=0.0, scale=sigma_frac)))


def _apply_perturbations(
    multipliers: dict[str, float],
    manifest: HazardParameterManifest,
    met: pd.DataFrame,
    support: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scale each parameter column by its sampled multiplier.

    Multiplicative perturbation preserves the temporal pattern (rolling
    windows, anomalies) — replacing the column with a scalar would zero
    its variance and silently destroy the hazard's signal.
    """
    m, s = met.copy(), support.copy()
    by_name = {p.name: p for p in manifest.parameters}
    for name, mult in multipliers.items():
        spec = by_name[name]
        target = m if spec.source == "met" else s
        if name not in target.columns:
            continue
        col = target[name].astype(float)
        scaled = col * mult
        # Clip to the parameter's physical range so we don't propagate
        # nonphysical values into the hazard kernels.
        target[name] = scaled.clip(lower=spec.low, upper=spec.high)
    return m, s


def monte_carlo(
    manifest: HazardParameterManifest,
    runner: HazardRunner,
    met: pd.DataFrame,
    support: pd.DataFrame,
    *,
    config: UQConfig | None = None,
) -> pd.DataFrame:
    """Run the Monte-Carlo sweep; return one row per sample.

    Columns: ``sample_id``, ``H``, then one column per perturbed parameter.
    """
    cfg = config or UQConfig()
    rng = np.random.default_rng(cfg.seed)
    rows = []
    for i in range(cfg.n_samples):
        multipliers = {
            p.name: _draw_multiplier(rng, cfg.sigma_frac)
            for p in manifest.parameters
        }
        m_pert, s_pert = _apply_perturbations(multipliers, manifest, met, support)
        H = _aggregate(runner(m_pert, s_pert), manifest.output_col)
        # Record the effective per-sample value (multiplier × baseline) so the
        # variance-share Pearson correlation against H sees a real signal.
        sampled_values = {
            p.name: p.baseline * multipliers[p.name] for p in manifest.parameters
        }
        rec = {"sample_id": i, "H": H, **sampled_values}
        rows.append(rec)
        if (i + 1) % 10 == 0:
            logger.info("%s UQ: %d/%d samples", manifest.hazard_key, i + 1, cfg.n_samples)
    return pd.DataFrame(rows)


def summarize(samples: pd.DataFrame) -> dict:
    """Mean / std / percentiles of the H column."""
    h = samples["H"].to_numpy(dtype=np.float64)
    if h.size == 0:
        return {}
    return {
        "n_samples": int(h.size),
        "H_mean": float(np.mean(h)),
        "H_std": float(np.std(h, ddof=1)) if h.size > 1 else 0.0,
        "H_p05": float(np.percentile(h, 5)),
        "H_p50": float(np.percentile(h, 50)),
        "H_p95": float(np.percentile(h, 95)),
    }


def variance_shares(samples: pd.DataFrame, manifest: HazardParameterManifest) -> pd.DataFrame:
    """One-at-a-time variance-reduction proxy for parameter importance.

    For each parameter we compute the *Pearson-squared* correlation between
    the sampled parameter values and the output H, then normalize so the
    shares sum to 100 % (visualisation as a donut). It is not a Sobol total
    index — it ignores interaction effects — but it costs zero extra
    pipeline runs and is a faithful first-order reading.
    """
    h = samples["H"].to_numpy(dtype=np.float64)
    rows = []
    for p in manifest.parameters:
        if p.name not in samples.columns:
            continue
        x = samples[p.name].to_numpy(dtype=np.float64)
        if x.std() < 1e-12 or h.std() < 1e-12:
            r2 = 0.0
        else:
            r = float(np.corrcoef(x, h)[0, 1])
            r2 = r * r
        rows.append({"parameter": p.name, "source": p.source, "r2": r2})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    total = float(df["r2"].sum())
    df["share_pct"] = (df["r2"] / total * 100.0) if total > 0 else 0.0
    return df.sort_values("share_pct", ascending=False).reset_index(drop=True)
