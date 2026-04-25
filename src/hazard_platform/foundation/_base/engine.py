"""Reserved for future pure-core engine abstractions.

The current pattern keeps per-engine math inline with the pipeline (matching
the existing hazard module pattern in ``src/hazard_platform/hazards/``). If a
stronger separation between pure-compute core and pandas orchestration is
introduced later, add the ``FoundationEngine`` ABC here.
"""
