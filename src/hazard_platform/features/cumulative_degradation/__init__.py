"""Cumulative Degradation Framework.

Long-horizon, physics-based degradation models for utility assets that
experience **gradual, irreversible damage** from sustained environmental
exposure. Three degradation modes share a common architecture:

1. **Corrosion** — electrochemical metal loss on conductors, hardware, and
   equipment enclosures (ISO 9224 / Feliu power-law kinetics).
2. **Wood Decay** — fungal rot of wood poles at the groundline section
   (Leicester / Wang-Leicester decay model).
3. **Thermal Aging** — aluminum conductor annealing from cumulative heat
   exposure + connector fatigue from thermal cycling.

Each model produces:

- ``daily_rate``  — instantaneous degradation rate from today's conditions
- ``cumulative_damage`` — integrated damage state over the asset's service life
- ``remaining_life_years`` — expected time to threshold crossing
- ``threshold_exceedance_prob`` — P(damage > critical | age, environment, horizon)
- ``inspection_priority`` — a [0,1] score combining damage state + rate trend

The framework consumes existing hazard model outputs (corrosion, soil,
thermal) as environmental drivers — it does NOT recompute them.
"""
