"""Spatio-temporal sensitivity / UQ over already-computed hazard gold tables.

These routines extract *regression-based* sensitivity proxies, temporal-
evolution patterns, and variance decompositions directly from a hazard's
year-long gold parquet — without re-running the production pipeline. They
are designed for the data-scientist / hazard-specialist consumer of the
dashboard who needs to (a) see *where and when* each driver matters, and
(b) carry that intel forward into EP planning or asset-condition work.

Public surface:

- :func:`per_cell_pearson_sensitivity` — per-hex Pearson r between a driver
  and H, used as a spatial sensitivity proxy.
- :func:`monthly_elasticity_matrix` — per-driver Pearson elasticity by
  calendar month; the canonical "which driver runs which season" view.
- :func:`conditional_elasticity_by_regime` — elasticity stratified into
  quartiles of the driver itself, so the user can see regime-dependent
  sensitivity (e.g. corrosion is RH-driven *only* once RH > 80 %).
- :func:`lag_autocorrelation` — per-cell autocorrelation function averaged
  across the state, with the e-folding decay timescale.
- :func:`spatiotemporal_variance_decomposition` — share of V(H) attributable
  to spatial (cell), temporal (day-of-year), and the interaction term.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# (7a) Per-cell spatial sensitivity proxy
# ---------------------------------------------------------------------------
def per_cell_pearson_sensitivity(
    gold: pd.DataFrame,
    *,
    driver_col: str,
    hazard_col: str,
    cell_col: str = "h3_index_res9",
) -> pd.DataFrame:
    """Per-cell Pearson r between ``driver_col`` and ``hazard_col`` over time.

    Cells in which the driver moves H more (in correlation magnitude) are
    "more sensitive" to that driver. Returned columns: ``cell_col``, ``r``,
    ``r_abs``, ``n``, ``centroid_lat``, ``centroid_lon``.
    """
    if driver_col not in gold.columns or hazard_col not in gold.columns:
        return pd.DataFrame(
            columns=[cell_col, "r", "r_abs", "n", "centroid_lat", "centroid_lon"]
        )

    rows = []
    for cell, sub in gold.groupby(cell_col, sort=False):
        x = sub[driver_col].to_numpy(dtype=np.float64)
        y = sub[hazard_col].to_numpy(dtype=np.float64)
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() < 3 or x[mask].std() < 1e-12 or y[mask].std() < 1e-12:
            r = float("nan")
        else:
            r = float(np.corrcoef(x[mask], y[mask])[0, 1])
        rows.append(
            {
                cell_col: cell,
                "r": r,
                "r_abs": abs(r) if np.isfinite(r) else float("nan"),
                "n": int(mask.sum()),
                "centroid_lat": float(sub["centroid_lat"].iloc[0]),
                "centroid_lon": float(sub["centroid_lon"].iloc[0]),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# (7b) Monthly elasticity matrix
# ---------------------------------------------------------------------------
def monthly_elasticity_matrix(
    gold: pd.DataFrame,
    *,
    drivers: list[str],
    hazard_col: str,
    date_col: str = "date",
) -> pd.DataFrame:
    """Per-driver Pearson elasticity by calendar month.

    Pearson r is converted to a sign-aware elasticity by multiplying by
    (σ_x / σ_H), giving the slope of a univariate linear fit — directly
    comparable in sign and magnitude to the standard elasticity definition.

    Returned columns: ``month``, ``driver``, ``elasticity``, ``r``.
    """
    g = gold.copy()
    g[date_col] = pd.to_datetime(g[date_col])
    g["month"] = g[date_col].dt.month
    rows = []
    for month, sub in g.groupby("month"):
        y = sub[hazard_col].to_numpy(dtype=np.float64)
        if y.std() < 1e-12 or y.size < 3:
            continue
        for d in drivers:
            if d not in sub.columns:
                continue
            x = sub[d].to_numpy(dtype=np.float64)
            mask = np.isfinite(x) & np.isfinite(y)
            if mask.sum() < 3 or x[mask].std() < 1e-12:
                r, slope = float("nan"), float("nan")
            else:
                r = float(np.corrcoef(x[mask], y[mask])[0, 1])
                slope = r * (y[mask].std() / x[mask].std())
            x_mean = float(np.nanmean(x[mask])) if mask.any() else float("nan")
            y_mean = float(np.nanmean(y[mask])) if mask.any() else float("nan")
            elast = (x_mean / y_mean) * slope if y_mean else float("nan")
            rows.append(
                {"month": int(month), "driver": d, "elasticity": elast, "r": r}
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# (7c) Conditional sensitivity stratified by driver quartile
# ---------------------------------------------------------------------------
def conditional_elasticity_by_regime(
    gold: pd.DataFrame,
    *,
    drivers: list[str],
    hazard_col: str,
    n_bins: int = 4,
) -> pd.DataFrame:
    """Pearson elasticity stratified into quartiles of each driver.

    Driver values are quantile-binned; within each bin the Pearson
    correlation and elasticity between driver and H are computed. The
    elasticity often jumps once the driver crosses a saturation
    threshold — the table makes that switch visible.

    Returned columns: ``driver``, ``regime`` ("Q1".."Qn"), ``regime_range``,
    ``r``, ``elasticity``, ``n``.
    """
    rows = []
    y = gold[hazard_col].to_numpy(dtype=np.float64)
    for d in drivers:
        if d not in gold.columns:
            continue
        x = gold[d].to_numpy(dtype=np.float64)
        finite = np.isfinite(x) & np.isfinite(y)
        if finite.sum() < n_bins * 5:
            continue
        # Per-quantile binning
        edges = np.unique(np.quantile(x[finite], np.linspace(0, 1, n_bins + 1)))
        if len(edges) < 3:
            continue
        bins = np.digitize(x, edges[1:-1])
        for q in range(min(n_bins, len(edges) - 1)):
            mask = (bins == q) & finite
            if mask.sum() < 5:
                continue
            xq, yq = x[mask], y[mask]
            if xq.std() < 1e-12 or yq.std() < 1e-12:
                r, slope = 0.0, 0.0
            else:
                r = float(np.corrcoef(xq, yq)[0, 1])
                slope = r * (yq.std() / xq.std())
            x_mean = float(np.mean(xq)); y_mean = float(np.mean(yq))
            elast = (x_mean / y_mean) * slope if y_mean else float("nan")
            rows.append(
                {
                    "driver": d,
                    "regime": f"Q{q + 1}",
                    "regime_low": float(edges[q]),
                    "regime_high": float(edges[q + 1]),
                    "r": r, "elasticity": elast, "n": int(mask.sum()),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# (7e) Lag autocorrelation + e-folding timescale
# ---------------------------------------------------------------------------
def lag_autocorrelation(
    gold: pd.DataFrame,
    *,
    hazard_col: str,
    cell_col: str = "h3_index_res9",
    date_col: str = "date",
    max_lag: int = 30,
) -> tuple[np.ndarray, float]:
    """Cross-cell-mean autocorrelation function up to ``max_lag`` days.

    Returns ``(acf, e_fold_days)``. ``e_fold_days`` is the smallest lag at
    which the ACF drops below 1/e (~0.368) — the persistence timescale of
    the hazard.
    """
    g = gold[[cell_col, date_col, hazard_col]].copy()
    g[date_col] = pd.to_datetime(g[date_col])
    out = np.zeros(max_lag + 1, dtype=np.float64)
    counts = np.zeros(max_lag + 1, dtype=np.float64)
    for _, sub in g.groupby(cell_col, sort=False):
        sub = sub.sort_values(date_col)
        x = sub[hazard_col].to_numpy(dtype=np.float64)
        if x.size < max_lag + 2 or np.nanstd(x) < 1e-12:
            continue
        x = x - np.nanmean(x)
        denom = np.dot(x, x)
        if denom <= 0:
            continue
        for k in range(max_lag + 1):
            if k == 0:
                num = denom
            else:
                num = float(np.dot(x[:-k], x[k:]))
            out[k] += num / denom
            counts[k] += 1
    counts[counts == 0] = 1.0
    acf = out / counts
    e_fold = float("nan")
    for k in range(1, max_lag + 1):
        if acf[k] < 1 / np.e:
            e_fold = float(k); break
    return acf, e_fold


# ---------------------------------------------------------------------------
# (7f) Spatio-temporal variance decomposition
# ---------------------------------------------------------------------------
def spatiotemporal_variance_decomposition(
    gold: pd.DataFrame,
    *,
    hazard_col: str,
    cell_col: str = "h3_index_res9",
    date_col: str = "date",
) -> dict:
    """ANOVA-style decomposition of V(H) into spatial / temporal / residual.

    Decomposition:

      H_{cell,day} ≈ μ + α_{cell} + β_{day} + ε_{cell,day}

    where ``α`` is the cell anomaly from the grand mean (averaged over days)
    and ``β`` is the day anomaly. Variance shares:

      V_space      = Var_{cell}(α)
      V_time       = Var_{day}(β)
      V_residual   = Var_{cell, day}(ε)

    All normalized to fractions summing to 1 (plus a small numerical
    epsilon). Returns a dict with the three shares + the residual fraction.
    """
    g = gold[[cell_col, date_col, hazard_col]].copy()
    g[date_col] = pd.to_datetime(g[date_col])
    if len(g) == 0 or g[hazard_col].nunique() <= 1:
        return {"spatial": 0.0, "temporal": 0.0, "residual": 0.0}

    grand = float(g[hazard_col].mean())
    alpha = g.groupby(cell_col)[hazard_col].mean() - grand
    beta = g.groupby(date_col)[hazard_col].mean() - grand

    full = (
        g.assign(
            _alpha=g[cell_col].map(alpha),
            _beta=g[date_col].map(beta),
        )
    )
    eps = full[hazard_col] - grand - full["_alpha"] - full["_beta"]

    v_space = float(alpha.var(ddof=0))
    v_time = float(beta.var(ddof=0))
    v_res = float(eps.var(ddof=0))
    total = v_space + v_time + v_res
    if total <= 0:
        return {"spatial": 0.0, "temporal": 0.0, "residual": 0.0}
    return {
        "spatial": v_space / total,
        "temporal": v_time / total,
        "residual": v_res / total,
    }
