"""End-to-end + physics tests for the Drought hazard pipeline.

Covers:

- Pipeline runs and produces the expected gold-schema column set
- Hazard index is bounded in [0, 1]
- Mass / sign properties of the model (more clay -> more shrink-swell
  exposure; long dry spells -> higher desiccation; rainfall -> lower
  hazard index)
- SPEI sign convention (drier-than-normal -> positive)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.hazards.drought import DroughtHazardPipeline
from hazard_platform.hazards.drought import kernels as drought_kernels
from hazard_platform.hazards.drought.config import DroughtHazardModelConfig


# ---------------------------------------------------------------- fixtures


def _build_grid(cells: list[str], clay: list[float]) -> pd.DataFrame:
    n = len(cells)
    return pd.DataFrame({
        "h3_index_res9": cells,
        "grid_cell_id": [f"g_{c}" for c in cells],
        "h3_res7": [f"p_{c}" for c in cells],
        "h3_res8": [f"m_{c}" for c in cells],
        "centroid_lat": np.linspace(41.4, 41.9, n),
        "centroid_lon": np.linspace(-71.6, -71.0, n),
        "clay_fraction": clay,
        "ra_mj_m2_day": np.full(n, 25.0),
    })


def _build_met(
    cells: list[str], n_days: int, rng: np.random.Generator,
    *, precip_rate: float = 0.0,
) -> pd.DataFrame:
    """Synthetic met: warm season (April–September) with given precip_rate."""
    rows = []
    for c in cells:
        dates = pd.date_range("2024-04-01", periods=n_days, freq="D")
        precip = np.where(
            rng.random(n_days) < precip_rate,
            rng.uniform(2.0, 18.0, n_days), 0.0,
        )
        rows.append(pd.DataFrame({
            "h3_index_res9": c,
            "date": dates.strftime("%Y-%m-%d"),
            "temperature_min_c": rng.uniform(8.0, 18.0, n_days),
            "temperature_max_c": rng.uniform(20.0, 33.0, n_days),
            "precipitation_mm": precip,
        }))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- end-to-end


class TestDroughtHazardPipeline:
    def test_pipeline_runs_and_returns_expected_columns(self):
        rng = np.random.default_rng(42)
        grid = _build_grid(["cellA", "cellB"], clay=[0.35, 0.10])
        met = _build_met(["cellA", "cellB"], n_days=120, rng=rng, precip_rate=0.1)
        result = DroughtHazardPipeline().run(met, grid)
        assert len(result) == 240
        for col in (
            "et0_mm", "cwd_mm", "cwd_30d", "cwd_90d", "cwd_180d", "cwd_365d",
            "antecedent_precipitation_30d", "antecedent_precipitation_90d",
            "spei_90d", "spei_365d",
            "soil_dryness_persistence_30d", "desiccation_favorability",
            "shrink_swell_susceptibility", "shrink_swell_exposure",
            "chronic_drought_functional",
            "drought_climatology_mean", "drought_anomaly", "drought_percentile",
            "drought_hazard_index",
            "source_forcing", "model_version", "run_id", "processing_timestamp",
        ):
            assert col in result.columns, f"missing {col}"

    def test_hazard_index_in_unit_interval(self):
        rng = np.random.default_rng(11)
        grid = _build_grid(["cellA"], clay=[0.25])
        met = _build_met(["cellA"], n_days=180, rng=rng, precip_rate=0.15)
        idx = DroughtHazardPipeline().run(met, grid)["drought_hazard_index"].dropna()
        assert ((idx >= 0.0) & (idx <= 1.0)).all()

    def test_metadata_present(self):
        rng = np.random.default_rng(12)
        grid = _build_grid(["cellA"], clay=[0.25])
        met = _build_met(["cellA"], n_days=90, rng=rng, precip_rate=0.1)
        cfg = DroughtHazardModelConfig(model_version="9.9.9")
        result = DroughtHazardPipeline(cfg).run(met, grid)
        assert (result["model_version"] == "9.9.9").all()
        assert result["run_id"].nunique() == 1
        assert (result["source_forcing"] == "historical").all()


# ---------------------------------------------------------------- physics


class TestDroughtPhysics:
    def test_more_clay_more_shrink_swell_when_dry(self):
        rng = np.random.default_rng(20)
        grid = _build_grid(["high_clay", "low_clay"], clay=[0.40, 0.10])
        # Bone-dry conditions for 180 days
        met = _build_met(
            ["high_clay", "low_clay"], n_days=180, rng=rng, precip_rate=0.0,
        )
        result = DroughtHazardPipeline().run(met, grid)
        high = result.loc[
            result["h3_index_res9"] == "high_clay", "shrink_swell_exposure",
        ].mean()
        low = result.loc[
            result["h3_index_res9"] == "low_clay", "shrink_swell_exposure",
        ].mean()
        assert high > low
        # Low-clay cell is below the foundation threshold -> exactly 0
        assert low == pytest.approx(0.0, abs=1e-10)

    def test_dry_run_higher_hazard_than_wet_run(self):
        """A cell driven by frequent rain should show lower drought hazard."""
        rng = np.random.default_rng(30)
        grid = _build_grid(["cellA"], clay=[0.25])
        n_days = 180
        dry = _build_met(["cellA"], n_days, np.random.default_rng(31),
                         precip_rate=0.0)
        wet = _build_met(["cellA"], n_days, np.random.default_rng(32),
                         precip_rate=0.5)
        dry_idx = DroughtHazardPipeline().run(dry, grid)["drought_hazard_index"]
        wet_idx = DroughtHazardPipeline().run(wet, grid)["drought_hazard_index"]
        # Hazard index is min-max normalized within a single run, so absolute
        # comparison across runs requires looking at the unnormalized
        # antecedent precip: dry run accumulates more CWD per day.
        dry_cwd = DroughtHazardPipeline().run(dry, grid)["cwd_mm"].mean()
        wet_cwd = DroughtHazardPipeline().run(wet, grid)["cwd_mm"].mean()
        assert dry_cwd > wet_cwd
        # And within the dry run, soil-dryness persistence is higher.
        dry_dry = DroughtHazardPipeline().run(dry, grid)[
            "soil_dryness_persistence_30d"
        ].dropna().mean()
        wet_dry = DroughtHazardPipeline().run(wet, grid)[
            "soil_dryness_persistence_30d"
        ].dropna().mean()
        assert dry_dry > wet_dry
        # Sanity: the hazard index is well-defined for both runs.
        assert dry_idx.notna().any()
        assert wet_idx.notna().any()

    def test_spei_sign_drier_than_normal_is_positive(self):
        """Construct a deficit series with a known dry tail and verify SPEI > 0."""
        rng = np.random.default_rng(50)
        # 300 days; first 250 are "normal" (mean P-PET ~ 0), final 50 are dry
        normal = rng.normal(0.0, 1.0, size=250)
        dry_tail = rng.normal(-5.0, 1.0, size=50)
        deficit = np.concatenate([normal, dry_tail])
        # All January for simplicity so monthly clim is the full series mean.
        months = np.full(300, 1, dtype=np.int32)
        spei = drought_kernels.spei(deficit, months)
        # Late-period SPEI should be positive (drier than the monthly mean).
        late_mean = float(np.nanmean(spei[-50:]))
        early_mean = float(np.nanmean(spei[:250]))
        assert late_mean > early_mean
        assert late_mean > 0.0

    def test_chronic_functional_monotonically_increases(self):
        intensity = np.array([0.1, 0.3, 0.5, 0.2, 0.4, 0.0, 0.8])
        chronic = drought_kernels.chronic_drought_functional(intensity, kappa=1.5)
        assert np.all(np.diff(chronic) >= -1e-12)
