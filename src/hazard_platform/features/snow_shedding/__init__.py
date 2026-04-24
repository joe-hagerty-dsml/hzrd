"""Snow Shedding Support Model (Section 5F).

Consumes the precursor tables produced by
:mod:`hazard_platform.features.snow_shedding_support` and computes:

- shedding probability support (σ of baseline favorability)
- shedding intensity support (probability × normalized load)
- rolling temporal features (μ, max, cumulative, persistence)
- chronic release functional
- climatology, anomaly, percentile rank
- final snow_shedding_support_index (bounded sigmoid composite)
- deterministic and probabilistic forecast propagation

This is the model itself (not its precursor framework).
"""
