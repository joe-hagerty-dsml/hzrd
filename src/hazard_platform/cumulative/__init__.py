"""Unified cumulative-hazard layer applied across every hazard model.

The platform's hazard pipelines produce a *daily* hazard index per cell.
This module turns that daily series into the time-integrated cumulative,
survival, time-to-threshold, and damage-accumulation quantities every
asset-management workflow ultimately wants:

- :func:`accumulate_hazard` adds running totals, per-window cumulatives,
  exceedance counts and peak-to-date columns.
- :mod:`.survival` exposes survival-function, failure-probability, and
  per-cell time-to-threshold computations.
- :mod:`.damage` implements Miner's-rule fatigue accumulation (for
  wind/ice/snow/line-slap) and ISO-style cumulative corrosion mass loss.
- :mod:`.viz` is the Plotly companion: cumulative time series with
  cross-cell envelopes, survival curves, time-to-threshold histograms,
  damage envelopes.

Every routine is *per cell* and consumes the canonical gold schema, so a
single :func:`apply` call decorates a hazard's gold table with the full
cumulative suite in one pass.
"""

from __future__ import annotations

from hazard_platform.cumulative import viz
from hazard_platform.cumulative.core import (
    CumulativeHazardConfig,
    accumulate_hazard,
    stamp_cumulative_columns_added,
)
from hazard_platform.cumulative.damage import (
    CorrosionConfig,
    MinerConfig,
    append_damage,
    corrosion_mass_loss,
    miner_damage,
)
from hazard_platform.cumulative.survival import (
    SurvivalConfig,
    append_survival,
    failure_probability,
    survival_function,
    time_to_threshold,
)

# Per-hazard damage-kind mapping — picked up by the orchestrator so the
# correct damage model is applied automatically to each hazard.
HAZARD_DAMAGE_KIND: dict[str, str] = {
    "wind":          "miner",
    "ice":           "miner",
    "snow":          "miner",
    "snow_shedding": "miner",
    "line_slap":     "miner",
    "corrosion":     "corrosion",
    # Frost heave IS cyclic fatigue: each freeze-thaw cycle lifts and drops
    # the same foundation, and the damage is in the repetition rather than
    # in any single cycle's magnitude. That is exactly Miner's rule, which
    # is why this one gets it and the other slow-onset hazards do not.
    "frost_heave":   "miner",
    # Wet-dry cycling is the platform's most literal fatigue problem:
    # the model already accumulates amplitude-weighted damage per
    # half-cycle internally, so Miner is the consistent choice here.
    "wet_dry":       "miner",
    # Salt spray drives corrosion, not cyclic fatigue: accumulated
    # chloride loading degrades a surface monotonically rather than
    # through load reversals, so it shares the corrosion kind.
    "salt_spray":    "corrosion",
    # Wind fatigue is the most literal Miner case in the platform: the
    # model already computes an endurance-limited S-N damage sum on
    # bending strain internally.
    "wind_fatigue":  "miner",
    # Galloping is deliberately NOT Miner. It is tempting - the motion is
    # cyclic at 0.1-1 Hz - but the damage that matters is a phase-contact
    # flashover during a single episode, an EVENT, and the conductor is
    # undamaged once the ice melts. The shock loading on hardware that would
    # justify a fatigue sum is not what the index scores. So
    # cumulative-only, like thermal_sag and flood.
    # Thermal sag is an event/threshold hazard, not an accumulation: a
    # clearance violation on a hot calm afternoon is a discrete
    # exposure, and the span recovers completely when it cools. So
    # cumulative-only, no damage kind - like flood.
    # drought, soil, thermal, flood accumulate as cumulative-only — Miner's
    # rule isn't a natural fit for slow-onset hydrologic / thermal stress,
    # nor for flood, where damage is event-driven inundation rather than
    # cyclic fatigue.
}


def apply(
    gold,
    *,
    hazard_col: str,
    hazard_key: str | None = None,
    cell_col: str = "h3_index_res9",
    date_col: str = "date",
    cumulative_config: CumulativeHazardConfig | None = None,
    survival_config: SurvivalConfig | None = None,
    add_damage: bool = True,
):
    """One-shot decorator: append the full cumulative suite to ``gold``.

    1. :func:`accumulate_hazard`
    2. :func:`append_survival`
    3. :func:`append_damage` (when ``add_damage`` and ``hazard_key`` is mapped).
    """
    g = accumulate_hazard(
        gold, hazard_col=hazard_col, cell_col=cell_col, date_col=date_col,
        config=cumulative_config,
    )
    g = append_survival(
        g, hazard_col=hazard_col, config=survival_config,
    )
    if add_damage and hazard_key is not None and hazard_key in HAZARD_DAMAGE_KIND:
        g = append_damage(
            g, hazard_col=hazard_col, cell_col=cell_col, date_col=date_col,
            kind=HAZARD_DAMAGE_KIND[hazard_key],
        )
    return g


__all__ = [
    "CorrosionConfig",
    "CumulativeHazardConfig",
    "HAZARD_DAMAGE_KIND",
    "MinerConfig",
    "SurvivalConfig",
    "accumulate_hazard",
    "append_damage",
    "append_survival",
    "apply",
    "corrosion_mass_loss",
    "failure_probability",
    "miner_damage",
    "stamp_cumulative_columns_added",
    "survival_function",
    "time_to_threshold",
    "viz",
]
