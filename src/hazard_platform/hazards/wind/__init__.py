"""Wind loading hazard model.

Physics-first wind hazard computation implementing terrain-adjusted wind loading,
coastal amplification, gust modeling, dynamic pressure, temporal operators,
extreme event detection, spatial smoothing, climatology, anomaly detection,
fatigue accumulation, and composite hazard indexing.
"""

from hazard_platform.hazards.wind.pipeline import WindHazardPipeline

__all__ = ["WindHazardPipeline"]
