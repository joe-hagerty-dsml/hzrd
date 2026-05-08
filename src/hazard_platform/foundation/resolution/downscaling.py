"""Source -> hex downscaling (skeleton).

TODO: implement nearest / bilinear / lapse-rate corrected /
topographic-corrected / terrain-exposure-adjusted variants per the spec
when the first 4 km met source is wired in.
"""

from __future__ import annotations


def downscale_to_hex(source_df, *, source_resolution_m: float, target_hex_df, variable: str, method: str):
    raise NotImplementedError("foundation/resolution/downscaling.downscale_to_hex: TODO")
