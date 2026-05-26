"""Multi-source observation fusion.

When several sensors observe the same cell+variable+date, fuse them into a
single best estimate weighted by each observation's confidence::

    x = sum_i(c_i * y_i) / sum_i(c_i)      over non-NaN observations

This N-source weighted mean is distinct from the *pairwise* forecast<->obs
update in :mod:`hazard_platform.foundation.assimilation.blending` (which
answers "given a model state and one observation, what's the analysis?");
fusion answers "given several observations and no model state, what's the
consensus?". :func:`fuse_observations` also returns a per-variable fusion log.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def confidence_weighted_blend(
    observations: np.ndarray, confidences: np.ndarray
) -> float:
    """Confidence-weighted mean of one cell+variable+date's observations.

    NaN observations (and their weights) are dropped. Returns NaN if no valid
    observation remains or all confidences are zero.
    """
    y = np.asarray(observations, dtype=np.float64)
    c = np.asarray(confidences, dtype=np.float64)
    if y.shape != c.shape:
        raise ValueError(f"observations shape {y.shape} != confidences shape {c.shape}")
    valid = ~np.isnan(y) & (c > 0)
    if not valid.any():
        return float("nan")
    w = c[valid]
    return float(np.dot(w, y[valid]) / w.sum())


def fuse_observations(
    data: pd.DataFrame,
    *,
    value_col: str = "observation_value",
    confidence_col: str = "observation_confidence",
    sensor_col: str = "source_sensor",
    group_cols: tuple[str, ...] = ("h3_index_res9", "variable", "date"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fuse multi-source observations per group into a single estimate.

    Args:
        data: Long observation frame (post mask/composite/gap-fill).
        value_col / confidence_col / sensor_col: Column names.
        group_cols: Columns that identify one fusion target.

    Returns:
        ``(fused_df, fusion_log_df)``. ``fused_df`` has one row per group with
        the fused ``value_col`` and a summed ``observation_confidence`` capped
        at 1.0. ``fusion_log_df`` records, per variable, the method, the set of
        contributing sensors, and their normalized blend weights.
    """
    if len(data) == 0:
        fused_cols = [*group_cols, value_col, confidence_col]
        log_cols = ["variable", "fusion_method", "source_sensors", "blend_weights"]
        return pd.DataFrame(columns=fused_cols), pd.DataFrame(columns=log_cols)

    fused_records = []
    sensor_weight: dict[str, dict[str, float]] = {}

    for keys, group in data.groupby(list(group_cols)):
        y = group[value_col].to_numpy(dtype=np.float64)
        c = group[confidence_col].to_numpy(dtype=np.float64)
        fused = confidence_weighted_blend(y, c)
        rec = dict(zip(group_cols, keys, strict=True))
        rec[value_col] = fused
        # Consensus confidence: blended sources reinforce -> sum, capped at 1.
        rec[confidence_col] = float(min(1.0, np.nansum(np.where(~np.isnan(y), c, 0.0))))
        fused_records.append(rec)

        variable = rec["variable"]
        acc = sensor_weight.setdefault(variable, {})
        valid = ~np.isnan(y) & (c > 0)
        for sensor, weight in zip(group[sensor_col].to_numpy()[valid], c[valid], strict=True):
            acc[sensor] = acc.get(sensor, 0.0) + float(weight)

    log_records = []
    for variable, weights in sensor_weight.items():
        total = sum(weights.values()) or 1.0
        norm = {s: round(w / total, 4) for s, w in weights.items()}
        log_records.append(
            {
                "variable": variable,
                "fusion_method": "confidence_weighted_blend",
                "source_sensors": ",".join(sorted(weights)),
                "blend_weights": ",".join(f"{s}:{norm[s]}" for s in sorted(norm)),
            }
        )

    return pd.DataFrame(fused_records), pd.DataFrame(log_records)
