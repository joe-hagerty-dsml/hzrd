"""Thermal stress hazard model pipeline.

Orchestrates the full computation from daily temperature/radiation/VPD
observations through all physics to produce the thermal hazard output.
"""

from __future__ import annotations

import logging
import uuid

import numpy as np
import pandas as pd

from hazard_platform.foundation.energy_balance import kernels as _eb_kernels
from hazard_platform.foundation.temporal import panels as _panels
from hazard_platform.foundation.uncertainty.confidence import default_hazard_confidence
from hazard_platform.hazards import met_columns
from hazard_platform.hazards.thermal import kernels
from hazard_platform.hazards.thermal.config import ThermalHazardModelConfig

logger = logging.getLogger(__name__)


class ThermalHazardPipeline:
    """Orchestrates the thermal stress hazard model.

    Sections:
    1. Validation (S2)
    2. Core derived (S3)
    3. Degree days (S4)
    4. Hot/cold thresholds (S5)
    5. Solar loading (S6)
    6. Thermal cycles (S7)
    7. Baseline favorability (S8)
    8. Temporal operators (S9)
    9. Climatology & anomaly (S10)
    10. Chronic fatigue (S12)
    11. Hazard index (S13)

    Args:
        config: Thermal hazard model configuration.
    """

    def __init__(self, config: ThermalHazardModelConfig | None = None) -> None:
        self.config = config or ThermalHazardModelConfig()
        self.run_id = str(uuid.uuid4())

    def run(
        self,
        met_df: pd.DataFrame,
        support_df: pd.DataFrame,
        source_forcing: str = "historical",
    ) -> pd.DataFrame:
        """Execute the thermal hazard pipeline.

        Args:
            met_df: Meteorological DataFrame with columns:
                h3_index_res9, date, temperature_min_c, temperature_max_c,
                radiation_wm2, vpd_kpa.
            support_df: Spatial support with h3_index_res9, grid_cell_id,
                h3_res7, h3_res8, centroid_lat, centroid_lon.
            source_forcing: Forcing source label.

        Returns:
            Complete hazard output DataFrame.
        """
        logger.info("Starting thermal hazard pipeline (run_id=%s)", self.run_id)
        cfg = self.config

        if len(met_df) == 0:
            return pd.DataFrame()

        support_lookup = self._build_support_lookup(support_df)
        met = _panels.sort_for_panels(met_df)
        blocks = _panels.build_cell_panels(
            met,
            max_cells_per_panel=cfg.execution.max_cells_per_panel,
            keep_cells=support_lookup,
        )
        if not blocks:
            return pd.DataFrame()
        logger.info(
            "Processing %d cells in %d panel(s)",
            sum(b.n_cells for b in blocks), len(blocks),
        )

        all_results = [
            self._process_panel(block, met, support_lookup) for block in blocks
        ]
        result = (
            all_results[0]
            if len(all_results) == 1
            else _panels.restore_panel_order(
                pd.concat(all_results, ignore_index=True),
            )
        )
        if len(all_results) == 1:
            result = result.drop(columns=["_panel_cell_rank"])

        result = self._apply_global_normalization(result)
        result = self._compute_hazard_index(result)

        result["source_forcing"] = source_forcing
        result["model_version"] = cfg.model_version
        result["config_version"] = "1.0"
        result["run_id"] = self.run_id
        result["processing_timestamp"] = pd.Timestamp.now()
        # Phase 4e: foundation-wired confidence score.
        coverage = (
            result["coverage_flag"].fillna(False).astype(bool).to_numpy()
            if "coverage_flag" in result.columns
            else __import__("numpy").ones(len(result), dtype=bool)
        )
        result["confidence_score"] = default_hazard_confidence(coverage)

        logger.info("Pipeline complete: %d output rows", len(result))
        return result

    def _build_support_lookup(self, support_df: pd.DataFrame) -> dict[str, dict]:
        lookup: dict[str, dict] = {}
        for _, row in support_df.iterrows():
            cell = row["h3_index_res9"]
            lookup[cell] = {
                "grid_cell_id": row.get("grid_cell_id", ""),
                "h3_res7": row.get("h3_res7", ""),
                "h3_res8": row.get("h3_res8", ""),
                "centroid_lat": float(row.get("centroid_lat", 0.0) or 0.0),
                "centroid_lon": float(row.get("centroid_lon", 0.0) or 0.0),
            }
        return lookup

    def _process_panel(
        self,
        panel: _panels.CellPanel,
        met: pd.DataFrame,
        support_lookup: dict[str, dict],
    ) -> pd.DataFrame:
        """Run every section for a whole ``(n_cells, n_days)`` panel.

        Each kernel below is the same call the per-cell implementation
        made; it just receives a 2-D panel instead of a 1-D series.
        Elementwise kernels broadcast, the rolling kernels reduce along
        the time (last) axis, and the climatology kernels have explicit
        ``*_panel`` counterparts. Cells never interact, so the results
        are identical to processing each cell alone.
        """
        cfg = self.config
        n_cells, n_days = panel.n_cells, panel.n_days
        shape = (n_cells, n_days)

        def _met(name: str, default: float) -> np.ndarray:
            if name in met.columns:
                return panel.gather(met[name].to_numpy(dtype=np.float64))
            return np.full(shape, default, dtype=np.float64)

        # ── Extract arrays ──────────────────────────────────────────
        t_min = _met("temperature_min_c", 5.0)
        t_max = _met("temperature_max_c", 15.0)
        rad = _met("radiation_wm2", 150.0)
        vpd = _met("vpd_kpa", 1.0)
        # WIND, read for the first time here. The cold arm is scored
        # against "Extreme Cold/Wind Chill" and could not compute the
        # quantity the label is named for. Resolved through the canonical
        # alias table so a renamed column fails loudly rather than
        # silently defaulting - the defect that ran four hazards on a
        # constant 75 % humidity.
        wind_col = met_columns.first_present(
            met_columns.WIND_SPEED, met.columns,
        )
        if wind_col is None:
            logger.warning(
                "met frame has none of %s, so wind chill falls back to the "
                "air temperature and the cold arm loses the quantity its "
                "label is named for", list(met_columns.WIND_SPEED),
            )
            wind = np.zeros(shape, dtype=np.float64)
        else:
            wind = panel.gather(met[wind_col].to_numpy(dtype=np.float64))
        # From t_min, not t_mean: the coldest moment of the day is what an
        # Extreme Cold warning is issued for, and it is what the 0.9501
        # measurement used.
        chill = _eb_kernels.wind_chill_c(t_min, wind)

        # Coverage reflects the *raw* observation, before validation
        # substitutes anything, so it is read straight off the frame.
        if "temperature_min_c" not in met.columns:
            raise ValueError(
                "met_df must provide 'temperature_min_c' to derive coverage_flag",
            )
        coverage = ~np.isnan(
            panel.gather(met["temperature_min_c"].to_numpy(dtype=np.float64)),
        )

        # ── S2: Validation ──────────────────────────────────────────
        t_min = kernels.validate_temperature(
            t_min, cfg.validation.temp_min_c, cfg.validation.temp_max_c,
        )
        t_max = kernels.validate_temperature(
            t_max, cfg.validation.temp_min_c, cfg.validation.temp_max_c,
        )
        # Enforce Tmin <= Tmax. NaN comparisons are False, so NaN pairs
        # are left alone exactly as the per-cell version left them.
        swap = t_min > t_max
        if np.any(swap):
            t_min, t_max = np.where(swap, t_max, t_min), np.where(swap, t_min, t_max)
        rad = kernels.validate_radiation(rad, cfg.validation.radiation_max_wm2)
        vpd = np.clip(np.nan_to_num(vpd, nan=0.0), 0.0, 10.0)

        # ── S3: Core derived ────────────────────────────────────────
        t_mean = kernels.mean_temperature(t_min, t_max)
        delta_t = kernels.diurnal_range(t_min, t_max)

        # ── S4: Degree days ─────────────────────────────────────────
        hdd = kernels.heating_degree_days(t_mean, cfg.degree_day.base_heat_c)
        cdd = kernels.cooling_degree_days(t_mean, cfg.degree_day.base_cool_c)

        # ── S5: Threshold states ────────────────────────────────────
        i_hot = kernels.hot_day_indicator(t_max, cfg.threshold.hot_day_c)
        i_freeze = kernels.freeze_indicator(t_min, cfg.threshold.freeze_c)

        # ── S6: Solar loading ───────────────────────────────────────
        q_solar = kernels.solar_thermal_loading(
            rad, t_mean, vpd,
            w_rad=cfg.solar.w_rad, w_temp=cfg.solar.w_temp, w_vpd=cfg.solar.w_vpd,
        )

        # ── S8: Baseline favorability ───────────────────────────────
        # _safe_normalize is min-max over its input. The per-cell version
        # normalized within one cell, so it is applied per row here.
        bl = cfg.baseline
        t_base = kernels.thermal_baseline_favorability(
            kernels._safe_normalize(t_mean),
            kernels._safe_normalize(delta_t),
            q_solar,
            kernels._safe_normalize(cdd),
            kernels._safe_normalize(hdd),
            b1=bl.b1_tmean, b2=bl.b2_diurnal, b3=bl.b3_solar,
            b4=bl.b4_cdd, b5=bl.b5_hdd,
        )

        # ── S9: Temporal operators ──────────────────────────────────
        # Partial windows during spin-up, so neither the emitted columns nor
        # the composite index has a blind first month. cumulative_thermal_
        # exposure_30d feeds the index directly; a plain trailing window
        # there stepped it up 0.27 on the day the window filled.
        tmean_30d = kernels.rolling_mean_partial(t_mean, 30)
        cum_30 = kernels.rolling_sum_partial(t_base, 30)
        cum_90 = kernels.rolling_sum_partial(t_base, 90)
        cum_365 = kernels.rolling_sum_partial(t_base, 365)
        hot_30d = kernels.rolling_count_true(i_hot, 30)
        freeze_30d = kernels.rolling_count_true(i_freeze, 30)

        # ── S10: Climatology ────────────────────────────────────────
        # Every cell in a panel shares one date axis, so the month vector
        # is shared too.
        months = panel.dates.month.to_numpy().astype(np.int32)
        clim_mean = kernels.monthly_climatology_panel(t_mean, months)
        clim_std = kernels.monthly_climatology_std_panel(t_mean, months)
        clim_mean_ts = kernels.monthly_climatology_series_panel(clim_mean, months)
        t_anom = kernels.anomaly_panel(t_mean, months, clim_mean)
        t_anom_norm = kernels.normalized_anomaly_panel(t_anom, months, clim_std)
        pct_rank = kernels.empirical_percentile_rank_panel(t_mean)

        # ── S12: Chronic fatigue ────────────────────────────────────
        d_thermal = kernels.chronic_baseline_functional(
            t_base, cfg.chronic.kappa_baseline,
        )

        # ── Build output ────────────────────────────────────────────
        flat = panel.flatten
        support = [support_lookup[c] for c in panel.cells]

        def cell_col(key: str, default: object) -> np.ndarray:
            return np.repeat(
                np.array([s.get(key, default) for s in support]), n_days,
            )

        return pd.DataFrame({
            "h3_index_res9": np.repeat(panel.cells, n_days),
            "grid_cell_id": cell_col("grid_cell_id", ""),
            "h3_res7": cell_col("h3_res7", ""),
            "h3_res8": cell_col("h3_res8", ""),
            "centroid_lat": cell_col("centroid_lat", 0.0),
            "centroid_lon": cell_col("centroid_lon", 0.0),
            "date": np.tile(
                panel.dates.strftime("%Y-%m-%d").to_numpy(), n_cells,
            ),
            "timestamp": np.tile(panel.dates.to_numpy(), n_cells),
            "min_temperature": np.round(flat(t_min), 2),
            "max_temperature": np.round(flat(t_max), 2),
            "mean_temperature": np.round(flat(t_mean), 2),
            "diurnal_temperature_range": np.round(flat(delta_t), 2),
            "wind_speed": np.round(flat(wind), 2),
            "wind_chill_c": np.round(flat(chill), 2),
            "heating_degree_support": np.round(flat(hdd), 2),
            "cooling_degree_support": np.round(flat(cdd), 2),
            "hot_day_indicator": flat(i_hot),
            "freeze_indicator": flat(i_freeze),
            "solar_thermal_loading": np.round(flat(q_solar), 4),
            "thermal_baseline": np.round(flat(t_base), 6),
            "rolling_mean_temp_30d": np.round(flat(tmean_30d), 2),
            "cumulative_thermal_exposure_30d": np.round(flat(cum_30), 4),
            "cumulative_thermal_exposure_90d": np.round(flat(cum_90), 4),
            "cumulative_thermal_exposure_365d": np.round(flat(cum_365), 4),
            "chronic_thermal_functional": np.round(flat(d_thermal), 4),
            "hot_day_count_30d": np.round(flat(hot_30d), 0),
            "freeze_day_count_30d": np.round(flat(freeze_30d), 0),
            "temperature_climatology_mean": np.round(flat(clim_mean_ts), 2),
            "temperature_anomaly": np.round(flat(t_anom), 2),
            "temperature_anomaly_normalized": np.round(flat(t_anom_norm), 4),
            "temperature_percentile": np.round(flat(pct_rank), 2),
            "coverage_flag": flat(coverage).astype(bool),
            "_panel_cell_rank": np.repeat(panel.cell_rank, n_days),
        })

    def _apply_global_normalization(self, result: pd.DataFrame) -> pd.DataFrame:
        """Normalise each index term to [0, 1] across the run.

        Two terms enter as MAGNITUDES rather than as signed values, and that
        is the difference between a thermal-stress index and a heat index.

        Both ``mean_temperature`` and ``temperature_anomaly`` rise
        monotonically with temperature, so taken raw they say that the colder
        a day is the safer it is. Combined with the solar and hot-day terms,
        heat entered the composite through five paths and cold through one
        (``freeze_day_count_30d``), and the result was a model that ranked
        extreme cold BELOW mild weather: measured across a controlled -25 C to
        +40 C sweep it ran 0.237 at the cold extreme, 0.349 in the mild middle
        and 0.749 at the hot extreme.

        Against NOAA Storm Events over 95 counties the consequence was stark.
        Scored separately - which is the only way to see it, since pooling
        averages the two into one mediocre number - the shipped index reached
        AUC 0.925 on Excessive Heat and **0.118** on Extreme Cold/Wind Chill:
        not merely unskilled on cold but strongly anti-correlated with it.
        Taking the magnitude of both terms moves cold to 0.796 and costs heat
        0.013 (0.925 -> 0.912).

        The reference is the degree-day balance point, reused rather than
        reinvented: ``base_heat_c`` is the temperature at which neither
        heating nor cooling stress applies, which is exactly the origin that
        "thermally extreme in either direction" needs.

        This is a correction toward the model's own stated design, not a
        redefinition of it. The analytical sensitivity surrogate in
        ``sensitivity/analytical.py`` has always been two-sided -
        ``alpha * smooth_pos(T_max - 25)**2 + beta * smooth_pos(-5 - T_min)**2``
        penalises both extremes - as has this hazard's "Hot/cold thresholds"
        section, its ``freeze_day_count_30d`` output and its heating degree
        days. The composite was the only part that disagreed, and the published
        partial derivatives described behaviour the shipped index did not have.
        """
        comfort = self.config.degree_day.base_heat_c
        # Distance from the balance point, not raw temperature.
        two_sided = {
            "mean_temperature": np.abs(
                result["mean_temperature"].values.astype(np.float64) - comfort,
            ),
            "temperature_anomaly": np.abs(
                result["temperature_anomaly"].values.astype(np.float64),
            ),
        }
        for col, alias in [
            ("mean_temperature", "_tmean_n"),
            ("diurnal_temperature_range", "_diurnal_n"),
            ("solar_thermal_loading", "_solar_n"),
            ("hot_day_count_30d", "_hot_n"),
            ("freeze_day_count_30d", "_freeze_n"),
            ("cumulative_thermal_exposure_30d", "_cum_n"),
            ("chronic_thermal_functional", "_chronic_n"),
            ("temperature_anomaly", "_anom_n"),
        ]:
            values = two_sided.get(
                col, result[col].values.astype(np.float64),
            )
            result[alias] = kernels.min_max_normalize(values)

        # SIGNED temperature, for the split heat and cold arms.
        #
        # ``_tmean_n`` above is a two-sided MAGNITUDE about the balance
        # point, which is what a single index needs and is why that index
        # cannot beat either specialised baseline: it ranks "most extreme"
        # rather than "hottest" or "coldest". The arms need opposite signs,
        # so they get their own normalisations - heat rising with
        # temperature, cold rising as it falls.
        temperature = result["mean_temperature"].values.astype(np.float64)
        result["_tmean_heat_n"] = kernels.min_max_normalize(temperature)
        # THE COLD MAGNITUDE IS NOW WIND CHILL, not the mean temperature.
        # The label is "Extreme Cold/Wind Chill" and the arm was scored on
        # a quantity that ignored the wind half of its own name: measured,
        # chill from t_min reaches 0.9501 on that label against bare
        # -t_min's 0.9473, while the arm built on the mean reached 0.936
        # against -temperature_min_c's 0.947. Outside the NWS validity
        # domain the kernel returns the air temperature, so on a calm or
        # mild day this is the old quantity evaluated at t_min.
        result["_chill_cold_n"] = kernels.min_max_normalize(
            -result["wind_chill_c"].to_numpy(dtype=np.float64),
        )
        result["_tmean_cold_n"] = kernels.min_max_normalize(-temperature)
        return result

    def _compute_hazard_index(self, result: pd.DataFrame) -> pd.DataFrame:
        hi = self.config.hazard_index
        result["thermal_hazard_index"] = kernels.thermal_hazard_index(
            result["_tmean_n"].values,
            result["_diurnal_n"].values,
            result["_solar_n"].values,
            result["_hot_n"].values,
            result["_freeze_n"].values,
            result["_cum_n"].values,
            result["_chronic_n"].values,
            result["_anom_n"].values,
            c1=hi.c1_tmean, c2=hi.c2_diurnal, c3=hi.c3_solar,
            c4=hi.c4_hot, c5=hi.c5_freeze, c6=hi.c6_cumulative,
            c7=hi.c7_chronic, c8=hi.c8_anomaly,
            scale=hi.sigmoid_scale, center=hi.sigmoid_center,
        )

        # SPLIT ARMS. Heat and cold are opposite hazards and a single scalar
        # must compromise; see kernels.thermal_heat_index_score. The
        # combined index above is retained unchanged for the dashboards and
        # for continuity, but the arms are what should be scored.
        hc = self.config.hazard_index
        result["thermal_heat_hazard_index"] = np.round(
            kernels.thermal_heat_index_score(
                result["_tmean_heat_n"].values,
                result["_solar_n"].values,
                result["_hot_n"].values,
                result["_cum_n"].values,
                h1=hc.h1_heat_magnitude, h2=hc.h2_solar,
                h3=hc.h3_hot_days, h4=hc.h4_cumulative,
                scale=hi.sigmoid_scale, center=hi.sigmoid_center,
            ), 6,
        )
        # THE OLD FORM, kept alongside so the change is attributable. Built
        # on the negated MEAN temperature, which is what the cold arm used
        # before wind chill. Scored as a rival in the Storm Events harness:
        # without it the before/after sits on two different footprints, and
        # a delta across footprints is the error this repository's own
        # method note exists to prevent - the recorded 0.936 was measured
        # against a baseline reading 0.947, while the same baseline reads
        # 0.899 on the current one.
        #
        # It cannot be recovered by rank-equivalence either: the sigmoid is
        # applied BEFORE the cell average, so a monotone transform of the
        # input does not give the same ordering after averaging.
        result["thermal_cold_hazard_index_tmean"] = np.round(
            kernels.thermal_cold_index_score(
                result["_tmean_cold_n"].values,
                result["_freeze_n"].values,
                c1=hc.k1_cold_magnitude, c2=hc.k2_freeze_days,
                scale=hi.sigmoid_scale, center=hi.sigmoid_center,
            ), 6,
        )
        result["thermal_cold_hazard_index"] = np.round(
            kernels.thermal_cold_index_score(
                result["_chill_cold_n"].values,
                result["_freeze_n"].values,
                c1=hc.k1_cold_magnitude, c2=hc.k2_freeze_days,
                scale=hi.sigmoid_scale, center=hi.sigmoid_center,
            ), 6,
        )
        result = result.drop(columns=[
            "_tmean_n", "_diurnal_n", "_solar_n", "_hot_n",
            "_freeze_n", "_cum_n", "_chronic_n", "_anom_n",
            "_tmean_heat_n", "_tmean_cold_n", "_chill_cold_n",
        ])
        result["thermal_hazard_index"] = np.round(result["thermal_hazard_index"], 6)
        return result

    def run_forecast(
        self, forecast_met_df: pd.DataFrame, support_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Run pipeline on forecast data."""
        col_map = {
            "forecast_temperature_min_c": "temperature_min_c",
            "forecast_temperature_max_c": "temperature_max_c",
            "forecast_temperature_mean_c": "temperature_mean_c",
            "forecast_radiation_wm2": "radiation_wm2",
            "forecast_vpd_kpa": "vpd_kpa",
            "forecast_valid_time": "date",
        }
        mapped = forecast_met_df.rename(
            columns={k: v for k, v in col_map.items() if k in forecast_met_df.columns},
        )
        return self.run(mapped, support_df, source_forcing="forecast")
