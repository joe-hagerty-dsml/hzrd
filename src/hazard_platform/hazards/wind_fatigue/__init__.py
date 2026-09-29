"""Wind-Induced Fatigue Support hazard model.

Foundation-consuming Phase-E hazard and a **support** model: it takes the
Wind hazard's gold output as an input and scores conductor strand fatigue
at suspension clamps from **aeolian vibration** - the small-amplitude,
high-frequency vortex-induced motion that fatigues strands where the
conductor is clamped.

Not the Wind hazard's fatigue term
----------------------------------

``hazards.wind`` already emits ``fatigue_damage`` as ``sum |q|^kappa`` on
dynamic pressure, which is monotone in wind: it says gales cause fatigue.
For aeolian vibration that has the sign backwards.

**The damaging regime is the benign-looking steady breeze, roughly
1-7 m/s**, for two independent reasons the model encodes separately:
sustained resonance needs *coherent* vortex shedding and strong winds are
too turbulent for it, and conductor self-damping rises steeply with
amplitude so the response saturates rather than growing. A site with
persistent light laminar wind accumulates far more conductor fatigue than
one with occasional storms, which makes this hazard close to uncorrelated
with the Wind Loading model it sits next to.

Two further inversions follow from the same physics:

- **Rough terrain protects.** High roughness means high turbulence
  intensity, which breaks up the shedding. Open water and smooth farmland
  are the dangerous fetches; forest and suburb are comparatively safe. In
  Wind Loading roughness merely reduces speed - here it is protective
  through a different channel entirely.
- **Cold, still nights are the classic condition.** Cooling tightens the
  conductor, raising tension and natural frequencies and lowering
  self-damping. The worst hour of a year is more likely a clear calm winter
  night than any storm.

Two structural features worth knowing
-------------------------------------

**No recovery term, on purpose.** Every other state recursion in this
platform needs one - fronts retreat, heave relaxes, cracks close, salt
washes off. Metal fatigue is irreversible, which is the content of Miner's
rule, so accumulation here is a plain monotone cumulative sum. That also
means the pipeline has no inner day loop at all: it is a single vectorized
pass over each panel.

**An endurance limit is what makes it discriminate.** Aeolian vibration
runs at 5-150 Hz, so an ordinary day is on the order of a million bending
cycles. Below a threshold bending strain no damage accrues however many
cycles pass; without that cut-off a monotone accumulator would drive every
cell past its endurance within a season and the output would be a map of
wherever the wind blows rather than a ranking.

Foundation delegations
----------------------

- ``terrain.roughness_length`` / ``wind_shelter``
- ``energy_balance.mean_temperature`` / ``diurnal_range``
- ``temporal.rolling.*`` / ``temporal.panels`` - windows + execution
- ``climatology.*``                           - clim / anomaly / percentile

Kept local: turbulence intensity from roughness (one consumer today, a
candidate for promotion to ``foundation.terrain`` if the Wind hazard ever
wants it), the Strouhal shedding frequency, the aeolian wind window, the
turbulence suppression, the tension/temperature factor, the vibration
amplitude, the Poffenberger-Swart-shaped bending strain, the
endurance-limited damage increment, the favorability composite and the
final index.
"""

from hazard_platform.hazards.wind_fatigue.pipeline import WindFatigueHazardPipeline

__all__ = ["WindFatigueHazardPipeline"]
