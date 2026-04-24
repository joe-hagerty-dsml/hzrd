"""Snow/Ice Dynamic Release and Line Slap Support Model (Section 5H).

Consumes the precursor tables produced by
:mod:`hazard_platform.features.dynamic_release_support` (Section 5G) and
produces:

- line slap probability support (σ of baseline favorability)
- line slap intensity support (probability × normalized antecedent state)
- rolling temporal features (μ, max, cumulative, persistence)
- chronic dynamic-release functional
- climatology, anomaly, percentile rank
- final line_slap_support_index (bounded sigmoid composite)
- deterministic + probabilistic forecast propagation

This is the model itself — NOT its precursor framework.
"""
