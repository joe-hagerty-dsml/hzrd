"""QA mask helpers (skeleton).

TODO: implement cloud / snow / sensor-QA / missing / water masks per
sensor (MODIS, Landsat, Sentinel-2 each have product-specific QA bands).
"""

from __future__ import annotations


def apply_cloud_mask(data, *, sensor: str):
    raise NotImplementedError("foundation/remote_sensing/qa_masks.apply_cloud_mask: TODO")


def apply_water_mask(data, *, sensor: str):
    raise NotImplementedError("foundation/remote_sensing/qa_masks.apply_water_mask: TODO")
