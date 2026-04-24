"""Runnable job entrypoints for hazard platform pipelines.

Modules here are thin wrappers that parse configuration, load data,
invoke the pipeline orchestrators, and (optionally) publish outputs to
Unity Catalog. The primary business logic lives in the
``hazard_platform`` packages; these job scripts contain only wiring.
"""
