"""Spatial smoothing utilities using neighbor-based kernels."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hazard_platform.config.models import SmoothingConfig


def build_kernel_weights(
    neighbor_table: pd.DataFrame,
    config: SmoothingConfig,
) -> pd.DataFrame:
    """Compute kernel weights from a neighbor distance table.

    Args:
        neighbor_table: DataFrame with h3_index, neighbor_index, distance_m.
        config: Smoothing configuration with kernel type and bandwidth.

    Returns:
        DataFrame with h3_index, neighbor_index, weight columns.
    """
    df = neighbor_table.copy()

    if config.kernel_type == "gaussian":
        bw = max(config.bandwidth_m, 1e-6)
        df["raw_weight"] = np.exp(
            -df["distance_m"] ** 2 / (2 * bw ** 2)
        )
    elif config.kernel_type == "inverse_distance":
        df["raw_weight"] = 1.0 / df["distance_m"].clip(lower=1.0)
    else:
        raise ValueError(f"Unknown kernel_type: {config.kernel_type}")

    # Filter out weights below minimum
    df = df[df["raw_weight"] >= config.min_weight].copy()

    # Normalize per cell
    group_sums = df.groupby("h3_index")["raw_weight"].transform("sum")
    df["weight"] = np.where(group_sums > 0, df["raw_weight"] / group_sums, 0.0)

    return df[["h3_index", "neighbor_index", "weight"]].copy()


def apply_spatial_smoothing(
    df: pd.DataFrame,
    value_cols: list[str],
    kernel_weights: pd.DataFrame,
    h3_col: str = "h3_index_res9",
    self_weight: float = 0.5,
) -> pd.DataFrame:
    """Apply spatial smoothing to value columns using kernel weights.

    For each cell, the smoothed value is a weighted average of the cell's
    own value (self_weight) and its neighbors' values (1 - self_weight,
    distributed by kernel weights).

    Args:
        df: Input DataFrame with H3 index and value columns.
        value_cols: Columns to smooth.
        kernel_weights: Kernel weight DataFrame (h3_index, neighbor_index, weight).
        h3_col: Name of the H3 index column in df.
        self_weight: Weight given to the cell's own value (0-1).

    Returns:
        DataFrame with smoothed value columns.
    """
    result = df.copy()

    # Build value lookup
    value_lookup = df.set_index(h3_col)[value_cols].to_dict("index")

    neighbor_weight = 1.0 - self_weight

    for col in value_cols:
        smoothed_values = []
        for _, row in result.iterrows():
            cell = row[h3_col]
            own_val = row[col]

            if pd.isna(own_val):
                smoothed_values.append(own_val)
                continue

            # Get neighbor contributions
            cell_neighbors = kernel_weights[kernel_weights["h3_index"] == cell]
            if len(cell_neighbors) == 0:
                smoothed_values.append(own_val)
                continue

            neighbor_sum = 0.0
            weight_sum = 0.0
            for _, nb_row in cell_neighbors.iterrows():
                nb_idx = nb_row["neighbor_index"]
                if nb_idx in value_lookup and not pd.isna(value_lookup[nb_idx].get(col)):
                    neighbor_sum += nb_row["weight"] * value_lookup[nb_idx][col]
                    weight_sum += nb_row["weight"]

            if weight_sum > 0:
                neighbor_avg = neighbor_sum / weight_sum
                smoothed = self_weight * own_val + neighbor_weight * neighbor_avg
            else:
                smoothed = own_val

            smoothed_values.append(round(smoothed, 4))

        result[col] = smoothed_values

    return result
