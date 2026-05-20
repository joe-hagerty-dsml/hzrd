"""Proves the Soil Saturation pipeline consumes foundation.hydrology.

Phase 4d switched ``SoilHazardPipeline`` from the in-package Brooks-Corey
balance (``kernels.run_water_balance`` + ``kernels.soil_drainage``) to a
foundation-driven loop (``foundation.hydrology.kernels.actual_infiltration``,
``drainage_above_field_capacity``, ``update_soil_storage``,
``soil_saturation``, ``actual_evapotranspiration``).

These tests pin the new integration:

1. The pipeline does NOT call the deprecated Brooks-Corey kernels.
2. The pipeline's per-cell water-balance output (``soil_moisture_mm``,
   ``saturation_ratio``, ``drainage_mm``) matches an independent
   reimplementation using only ``foundation.hydrology`` kernels.
3. Field-capacity drainage produces zero drainage below FC, monotone
   drainage above FC.
"""

from __future__ import annotations

from unittest import mock

import numpy as np
import pandas as pd
import pytest

from hazard_platform.foundation.hydrology import kernels as hydro_kernels
from hazard_platform.hazards.soil import kernels as soil_kernels
from hazard_platform.hazards.soil.pipeline import SoilHazardPipeline


def _grid(n_cells: int = 1) -> pd.DataFrame:
    return pd.DataFrame({
        "h3_index_res9": [f"cell_{i}" for i in range(n_cells)],
        "grid_cell_id": [f"g_{i}" for i in range(n_cells)],
        "h3_res7": [f"p_{i}" for i in range(n_cells)],
        "h3_res8": [f"m_{i}" for i in range(n_cells)],
        "centroid_lat": np.linspace(41.5, 41.9, n_cells),
        "centroid_lon": np.linspace(-71.5, -71.1, n_cells),
        "runoff_coefficient": np.full(n_cells, 0.3),
        "infiltration_capacity_mm_hr": np.full(n_cells, 10.0),
        "drainage_factor": np.full(n_cells, 0.5),
        "storage_capacity_mm": np.full(n_cells, 150.0),
        "surface_wetness_index": np.full(n_cells, 0.4),
        "lateral_redistribution_factor": np.full(n_cells, 0.3),
    })


def _met(cell: str, n_days: int, precip_mm: float, rng: np.random.Generator) -> pd.DataFrame:
    dates = pd.date_range("2024-05-01", periods=n_days, freq="D")
    return pd.DataFrame({
        "h3_index_res9": cell,
        "date": dates.strftime("%Y-%m-%d"),
        "temperature_min_c": rng.uniform(8.0, 14.0, n_days),
        "temperature_max_c": rng.uniform(18.0, 28.0, n_days),
        "temperature_mean_c": rng.uniform(13.0, 21.0, n_days),
        "precipitation_mm": np.full(n_days, precip_mm),
        "radiation_wm2": np.full(n_days, 200.0),
    })


def test_pipeline_does_not_call_deprecated_kernels():
    """``SoilHazardPipeline._process_cell`` no longer calls the legacy
    Brooks-Corey water-balance kernels."""
    rng = np.random.default_rng(20260514)
    grid = _grid()
    met = _met("cell_0", n_days=20, precip_mm=2.0, rng=rng)

    with mock.patch.object(
        soil_kernels, "run_water_balance", side_effect=AssertionError("called"),
    ), mock.patch.object(
        soil_kernels, "soil_drainage", side_effect=AssertionError("called"),
    ), mock.patch.object(
        soil_kernels, "water_balance_step", side_effect=AssertionError("called"),
    ):
        result = SoilHazardPipeline().run(met, grid)
    assert len(result) == 20


def test_pipeline_balance_matches_foundation_recomputation():
    """End-to-end: replay the foundation balance externally and confirm
    the pipeline's ``soil_moisture_mm`` / ``saturation_ratio`` /
    ``drainage_mm`` columns agree to floating-point tolerance."""
    rng = np.random.default_rng(20260515)
    n = 25
    grid = _grid()
    met = _met("cell_0", n_days=n, precip_mm=4.0, rng=rng)
    cfg = SoilHazardPipeline().config

    result = SoilHazardPipeline().run(met, grid).sort_values("date").reset_index(drop=True)

    # Reimplement the foundation balance independently for the same met.
    storage_cap = 150.0
    fc = storage_cap * cfg.threshold.field_capacity_fraction
    icap = 10.0 * 24.0
    runoff_c = 0.3
    s = storage_cap * cfg.water_balance.initial_saturation_fraction
    expected_storage = np.zeros(n)
    expected_sat = np.zeros(n)
    expected_drain = np.zeros(n)
    precip = np.full(n, 4.0)
    # Replay ET with the same Hargreaves call the pipeline uses.
    from hazard_platform.hazards.soil import kernels as sk
    t_min = met["temperature_min_c"].values
    t_max = met["temperature_max_c"].values
    t_mean = met["temperature_mean_c"].values
    et = sk.hargreaves_et(t_min, t_max, t_mean, np.full(n, 200.0))
    runoff = hydro_kernels.surface_runoff(precip, np.full(n, runoff_c))
    p_eff = hydro_kernels.effective_precipitation(precip, runoff)
    cap_arr = np.array([storage_cap])
    fc_arr = np.array([fc])
    for t in range(n):
        s_prev = np.array([s])
        sat_prev = hydro_kernels.soil_saturation(s_prev, cap_arr)[0]
        et_a = hydro_kernels.actual_evapotranspiration(
            np.array([et[t]]), np.array([sat_prev]),
        )[0]
        infil = hydro_kernels.actual_infiltration(
            p_eff_mm=np.array([p_eff[t]]),
            i_cap_mm=np.array([icap]),
            capacity_remaining_mm=np.array([storage_cap - s]),
        )[0]
        d_t = hydro_kernels.drainage_above_field_capacity(
            s_prev, field_capacity_mm=fc_arr, k_drain=cfg.water_balance.k_drain,
        )[0]
        s_new = hydro_kernels.update_soil_storage(
            s_prev,
            infiltration_mm=np.array([infil]),
            eta_mm=np.array([et_a]),
            drain_mm=np.array([d_t]),
            lateral_net_mm=np.array([0.0]),
            capacity_mm=cap_arr,
        )[0]
        expected_storage[t] = s_new
        expected_sat[t] = hydro_kernels.soil_saturation(np.array([s_new]), cap_arr)[0]
        expected_drain[t] = d_t
        s = s_new

    # The pipeline rounds to fixed decimal places before exposing the
    # columns; match those tolerances.
    np.testing.assert_allclose(
        result["soil_moisture_mm"].values, expected_storage, atol=0.011,
    )
    np.testing.assert_allclose(
        result["saturation_ratio"].values, expected_sat, atol=1e-4,
    )
    np.testing.assert_allclose(
        result["drainage_mm"].values, expected_drain, atol=1e-3,
    )


def test_field_capacity_drainage_zero_below_fc():
    """A cell with persistently dry conditions never reaches FC and
    therefore produces zero drainage."""
    rng = np.random.default_rng(20260516)
    grid = _grid()
    met = _met("cell_0", n_days=40, precip_mm=0.0, rng=rng)
    # Start dry by overriding initial saturation
    cfg = SoilHazardPipeline().config
    cfg.water_balance.initial_saturation_fraction = 0.0
    result = SoilHazardPipeline(cfg).run(met, grid)
    assert (result["drainage_mm"] == 0.0).all()


def test_field_capacity_drainage_monotone_above_fc():
    """When storage exceeds FC, drainage scales monotonically with the
    excess."""
    cap = 150.0
    fc = 100.0
    storages = np.array([90.0, 100.0, 110.0, 130.0, 150.0])
    drainage = hydro_kernels.drainage_above_field_capacity(
        storages, field_capacity_mm=np.full(5, fc), k_drain=0.20,
    )
    # Below FC -> 0; at FC -> 0; above FC -> increases.
    assert drainage[0] == pytest.approx(0.0)
    assert drainage[1] == pytest.approx(0.0)
    assert drainage[2] > 0.0
    assert drainage[3] > drainage[2]
    assert drainage[4] > drainage[3]
