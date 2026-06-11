"""Variance-based **Sobol indices** via the Saltelli sampling scheme.

For a model :math:`H = f(x_1, \\dots, x_d)`, Sobol indices decompose the
output variance V(H) into orthogonal contributions:

- **First-order index** :math:`S_i = V_{x_i}(E_{x_{\\sim i}}(H|x_i)) / V(H)`
  is the share of V(H) that disappears when :math:`x_i` is fixed, ignoring
  interactions. It answers "how much of the uncertainty does this parameter
  *alone* drive?".

- **Total-order index** :math:`S_{T_i} = E_{x_{\\sim i}}(V_{x_i}(H|x_{\\sim i})) / V(H)`
  is the share of V(H) that remains when *every other* parameter is fixed —
  capturing both :math:`x_i`'s main effect and all its interactions. The
  difference :math:`S_{T_i} - S_i` is the parameter's interaction strength.

This is a substantial upgrade over the Pearson-r² shares in :mod:`uq` because
it (a) captures interactions and (b) doesn't assume linearity. The Saltelli
sampler costs :math:`N(d+2)` model evaluations for ``n_base = N`` samples and
``d`` parameters; with ``N ~ 50`` and a small grid + short window each
run is ~1 s, so a full Sobol sweep is ~1 minute per hazard.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from hazard_platform.sensitivity.drivers import HazardRunner, _aggregate
from hazard_platform.sensitivity.parameters import (
    HazardParameterManifest, ParameterSpec,
)

logger = logging.getLogger(__name__)


@dataclass
class SobolConfig:
    """Saltelli sampling configuration."""

    #: Base sample count N. Total evaluations: N · (d + 2).
    n_base: int = 50
    #: PRNG seed.
    seed: int = 13
    #: Uniform-in-range vs log-uniform sampling.
    sampling: str = "uniform"  # currently only uniform supported


def _sample_matrix(
    rng: np.random.Generator, n_base: int, params: list[ParameterSpec],
) -> np.ndarray:
    """``n_base × d`` matrix, each column uniform on the parameter's range."""
    cols = []
    for p in params:
        cols.append(rng.uniform(low=p.low, high=p.high, size=n_base))
    return np.column_stack(cols)


def _apply_row(
    row: np.ndarray, params: list[ParameterSpec],
    met: pd.DataFrame, support: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Set every parameter on its source frame to its row value (multiplicatively)."""
    m, s = met.copy(), support.copy()
    for p, x_val in zip(params, row, strict=True):
        target = m if p.source == "met" else s
        if p.name not in target.columns:
            continue
        # Multiplicative perturbation around the column mean so temporal
        # structure is preserved (same trick the MC harness uses).
        col = target[p.name].astype(float).to_numpy()
        col_mean = np.nanmean(col)
        if abs(col_mean) < 1e-12:
            target[p.name] = float(x_val)
        else:
            target[p.name] = np.clip(col * (x_val / col_mean), p.low, p.high)
    return m, s


def _evaluate(
    matrix: np.ndarray, params: list[ParameterSpec], runner: HazardRunner,
    met: pd.DataFrame, support: pd.DataFrame, output_col: str,
) -> np.ndarray:
    out = np.empty(matrix.shape[0], dtype=np.float64)
    for i in range(matrix.shape[0]):
        m, s = _apply_row(matrix[i], params, met, support)
        out[i] = _aggregate(runner(m, s), output_col)
    return out


def saltelli_sample(
    rng: np.random.Generator, n_base: int, params: list[ParameterSpec],
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Saltelli's matrices ``A``, ``B``, and ``A_B^(i)`` for every parameter."""
    A = _sample_matrix(rng, n_base, params)
    B = _sample_matrix(rng, n_base, params)
    A_B = []
    for i in range(len(params)):
        Abi = A.copy()
        Abi[:, i] = B[:, i]
        A_B.append(Abi)
    return A, B, A_B


def sobol_indices(
    manifest: HazardParameterManifest,
    runner: HazardRunner,
    met: pd.DataFrame,
    support: pd.DataFrame,
    *,
    config: SobolConfig | None = None,
) -> pd.DataFrame:
    """Run the full Saltelli sweep; return one row per parameter with S_i and S_T."""
    cfg = config or SobolConfig()
    rng = np.random.default_rng(cfg.seed)
    params = list(manifest.parameters)

    logger.info(
        "%s Sobol: %d base samples, %d params, %d evaluations",
        manifest.hazard_key, cfg.n_base, len(params), cfg.n_base * (len(params) + 2),
    )

    A, B, A_B = saltelli_sample(rng, cfg.n_base, params)
    y_A = _evaluate(A, params, runner, met, support, manifest.output_col)
    y_B = _evaluate(B, params, runner, met, support, manifest.output_col)

    # Use the pooled variance over both base matrices for normalisation.
    var_y = float(np.var(np.concatenate([y_A, y_B]), ddof=1)) or 1e-12

    rows = []
    for i, p in enumerate(params):
        y_Ab = _evaluate(A_B[i], params, runner, met, support, manifest.output_col)
        # Saltelli (2010) estimators:
        #   V_i  ≈ mean( y_B * (y_Ab - y_A) )
        #   V_T  ≈ 0.5 * mean( (y_A - y_Ab)^2 )
        Vi = float(np.mean(y_B * (y_Ab - y_A)))
        Vti = float(0.5 * np.mean((y_A - y_Ab) ** 2))
        Si = Vi / var_y
        STi = Vti / var_y
        interaction = max(0.0, STi - Si)
        rows.append(
            {
                "parameter": p.name,
                "source": p.source,
                "S1": float(np.clip(Si, 0.0, 1.0)),
                "ST": float(np.clip(STi, 0.0, 1.0)),
                "interaction": float(np.clip(interaction, 0.0, 1.0)),
            }
        )
    df = pd.DataFrame(rows)
    # Sort by total-order index; that's the natural "importance" ranking.
    return df.sort_values("ST", ascending=False).reset_index(drop=True)
