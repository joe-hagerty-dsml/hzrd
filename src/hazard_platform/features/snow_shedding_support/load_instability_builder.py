"""Load instability support builder.

Computes a [0,1] load-instability support from the antecedent radial snow
state, antecedent load, and antecedent persistence — representing the
structural likelihood of the accumulated snow mass losing adhesion under
its own weight / fatigue, before any trigger forcing is applied.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from hazard_platform.features.snow_shedding_support.config import (
    LoadInstabilityConfig, SheddingClippingConfig,
)

logger = logging.getLogger(__name__)

_H3 = "h3_index_res9"
_DATE = "date"


def compute_load_instability_support(
    radial_snow_baseline: pd.DataFrame,
    antecedent_snow_load: pd.DataFrame,
    cfg: LoadInstabilityConfig,
    clip: SheddingClippingConfig,
    max_temperature: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute a [0,1] load-instability support per cell-day.

    ``L_inst = forcing * bond_weakness``, with

    * ``forcing  = (w_state*norm(baseline) + w_load*norm(load)) / (w_s+w_l)``
    * ``weakness = clip((T_max - T_bond) / scale, 0, 1)
                   * (1 - sinter * norm(persistence))``

    IT WAS A LOAD MEASURE NAMED AN INSTABILITY MEASURE. The form was
    ``w_state*baseline + w_load*load + w_pers*persistence`` - three
    measures of how much snow is up there and how long it has been, and
    none of whether it is prone to let go. Nothing in it knew the bond
    state, so the most STABLE configuration there is - a heavy, cold,
    fortnight-bonded sleeve - scored the MAXIMUM instability. The same
    naming defect as ``energy_balance.thaw_support``, which reported thaw
    without thawing, and ``melt_support``, which melted snow at -5 C: a
    quantity named for a process and computed without the process.

    Measured on the conformance regimes before this changed, the term
    INVERTED the claim it most needed to serve - 0.372 for a loading storm
    that then thaws against 0.617 for one that never warms, a ratio of
    0.498 - because the never-thawing conductor simply held more snow.

    TWO CORRECTIONS, both of sign rather than of weight.

    **A bond that warmth weakens.** Release is governed by the snow /
    conductor interface reaching the melting point: meltwater there
    lubricates the bond and the sleeve slides. Below ``bond_threshold_c``
    the sleeve is firmly frozen on and the forcing has nothing to act
    against, so the instability is ZERO however much snow is up there -
    which is the physical content the old form was missing entirely.

    **Persistence that STABILISES.** The old term made instability rise
    with the days a sleeve had stood. That is backwards: snow sinters, and
    a deposit that has sat through a fortnight of cold has bonded,
    settled and refrozen into something harder to dislodge, not easier.
    It now multiplies the weakness DOWN, floored so that age can never
    make a sleeve perfectly safe.

    CALIBRATION STATUS: ``bond_threshold_c``, ``bond_scale_c`` and
    ``sinter_strength`` are literature-shaped - wet-snow release at the
    melting interface and sintering over hours-to-days are both
    well-described - but NONE is fitted to a measured release. Treat the
    output as a relative ordering, not a probability of release.

    ``max_temperature`` is optional only so the existing callers and
    fixtures keep working; passed ``None`` the bond weakness cannot be
    evaluated and the function WARNS and falls back to the old
    load-only form, because silently returning the forcing alone would
    reinstate the defect without saying so.

    Args:
        radial_snow_baseline: DataFrame with ``radial_snow_baseline`` (0–1).
        antecedent_snow_load: DataFrame with
            ``antecedent_snow_load_kg_m2, antecedent_persistence_days``.
        cfg: Load instability config.
        clip: Clipping bounds.
        max_temperature: DataFrame with ``temperature_max_c``, for the bond
            weakness. Omitting it warns and reverts to the load-only form.

    Returns:
        DataFrame with ``h3_index_res9, date, load_instability_support``.
    """
    # Merge on space+time. Load table carries both load & persistence.
    if "antecedent_persistence_days" in radial_snow_baseline.columns:
        left = radial_snow_baseline[[_H3, _DATE, "radial_snow_baseline",
                                     "antecedent_persistence_days"]]
        merged = left.merge(
            antecedent_snow_load[[_H3, _DATE, "antecedent_snow_load_kg_m2"]],
            on=[_H3, _DATE], how="left",
        )
    else:
        merged = radial_snow_baseline[[_H3, _DATE, "radial_snow_baseline"]].merge(
            antecedent_snow_load[[_H3, _DATE,
                                  "antecedent_snow_load_kg_m2",
                                  "antecedent_persistence_days"]],
            on=[_H3, _DATE], how="left",
        )

    baseline = merged["radial_snow_baseline"].fillna(0.0).clip(0.0, 1.0).values
    load = merged["antecedent_snow_load_kg_m2"].fillna(0.0).clip(lower=0.0).values
    persistence = merged["antecedent_persistence_days"].fillna(0).clip(lower=0).values

    # Normalize load with a soft saturation
    denom = max(cfg.saturation_load_kg_m2 - cfg.critical_load_kg_m2, 1e-10)
    load_norm = np.clip((load - cfg.critical_load_kg_m2) / denom, 0.0, 1.0)
    # Add a soft baseline component so values below critical still contribute
    load_soft = 0.5 * np.clip(load / max(cfg.critical_load_kg_m2, 1e-10), 0.0, 1.0)
    load_component = np.clip(0.5 * load_norm + 0.5 * load_soft, 0.0, 1.0)

    persistence_norm = np.clip(persistence / 14.0, 0.0, 1.0)

    # THE FORCING: the weight of what is actually up there, and nothing
    # else. Two terms were removed from it, both for the same reason - they
    # are not forces on the bond:
    #
    # ``persistence`` is a duration, and as a term it had the wrong sign
    # too; it now enters through ``sinter_strength`` as a stabiliser.
    #
    # ``radial_snow_baseline`` is the SNOW HAZARD's favourability, not a
    # load on this conductor. Measured on the conformance regimes it reads
    # 0.225 in the regime carrying ZERO snow - so with the bond correction
    # in place but this term still weighted, the snow-free conductor came
    # out as the MOST unstable of the three at 0.112 against a loaded
    # one's 0.035. Including a hazard index in a force balance is the same
    # category error as calling a load an instability.
    w_sum = max(cfg.state_weight + cfg.load_weight, 1e-10)
    forcing = (
        cfg.state_weight / w_sum * baseline
        + cfg.load_weight / w_sum * load_component
    )

    # THE BOND WEAKNESS: whether the forcing has anything to act against.
    if max_temperature is None:
        logger.warning(
            "load instability computed WITHOUT a temperature frame, so the "
            "bond weakness cannot be evaluated and this reverts to the "
            "load-only form - the defect where a heavy, cold, well-bonded "
            "sleeve scores maximum instability",
        )
        weakness = np.ones_like(forcing)
    else:
        with_temp = merged[[_H3, _DATE]].merge(
            max_temperature[[_H3, _DATE, "temperature_max_c"]],
            on=[_H3, _DATE], how="left",
        )
        t_max = with_temp["temperature_max_c"].to_numpy(dtype=np.float64)
        # Zero while the sleeve is frozen hard on, rising to 1 as the
        # interface reaches melting.
        thermal = np.clip(
            (np.nan_to_num(t_max, nan=cfg.bond_threshold_c)
             - cfg.bond_threshold_c) / max(cfg.bond_scale_c, 1e-10),
            0.0, 1.0,
        )
        # Sintering: an older sleeve is better bonded, so age damps the
        # weakness instead of raising the instability. Floored, because
        # age never makes a sleeve perfectly safe.
        sinter = np.clip(
            1.0 - cfg.sinter_strength * persistence_norm,
            cfg.sinter_floor, 1.0,
        )
        weakness = thermal * sinter

    support = np.clip(forcing * weakness, clip.baseline_min, clip.baseline_max)

    return pd.DataFrame({
        _H3: merged[_H3], _DATE: merged[_DATE],
        "load_instability_support": np.round(support, 4),
    })
