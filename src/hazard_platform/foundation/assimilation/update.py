"""Assimilation update orchestrator (skeleton).

TODO: thread observation_registry rows through kalman_like / blending
and write to assimilation_update_log + assimilation_state_adjustments.
"""

from __future__ import annotations


def run_update(state, observations, *, mode: str):
    raise NotImplementedError("foundation/assimilation/update.run_update: TODO")
