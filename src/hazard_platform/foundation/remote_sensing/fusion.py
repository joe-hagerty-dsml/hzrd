"""Multi-source observation fusion (skeleton).

The Kalman-like fusion math itself lives in
:mod:`hazard_platform.foundation.assimilation.kalman_like`; this module
is the call-site that prepares observation pairs for assimilation.
"""

from __future__ import annotations


def confidence_weighted_blend(observations, confidences):
    raise NotImplementedError("foundation/remote_sensing/fusion.confidence_weighted_blend: TODO")
