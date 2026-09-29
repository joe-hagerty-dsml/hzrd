"""Galloping Support hazard model.

Foundation-consuming Phase-E hazard and a **support** model: it takes the
Ice *and* Wind hazards' gold outputs alongside meteorology and scores
self-excited, large-amplitude conductor oscillation - low frequency
(0.1-1 Hz) and whole metres at mid-span, driven by negative aerodynamic
damping on an ice-deformed conductor. It causes phase-to-phase flashover,
conductor clashing and shock loading on hardware and structures.

How this differs from the three hazards it sits between
-------------------------------------------------------

- **Ice Accretion** scores how much ice forms. Galloping needs ice, but the
  worst galloping is not the worst ice.
- **Wind Loading** scores static pressure. Galloping needs wind in a band,
  and decisively needs ice as well.
- **Line Slap / Dynamic Release** scores ice **leaving**: a shed triggers a
  single jump. Galloping is the opposite - ice **staying** on the wire for
  hours while the wind feeds a sustained oscillation. Same failure mode
  (phase contact), opposite trigger, opposite duration.

The distinguishing physics
--------------------------

**Galloping is an ice phenomenon, not a wind one.** A bare conductor is
essentially circular and aerodynamically stable; it does not gallop however
hard the wind blows. So the hazard is a *coincidence* of ice and wind and is
far rarer than either alone. With no ice gold supplied the onset is
identically zero, which is the correct answer rather than a missing input.

**More ice is not worse - the deposit SHAPE governs.** The Den Hartog
criterion makes instability depend on the lift slope, which depends on how
asymmetric the section is. Wet glaze near 0 C builds a thin eccentric
crescent on the windward face: highly unstable. Cold dry rime builds a
thick, nearly symmetric sleeve: comparatively stable. In the implemented
model eccentricity peaks at -1 C and is ~0 below -15 C, and the stability
margin is negative at moderate ice load but *positive at both trace and
heavy* loads. A heavy rime event can therefore be safer than a light glaze
one, and ranking cells by ice mass gets the order wrong - which is why this
model exists rather than reading the Ice index.

**The wind must be a crosswind, in a band.** Only the component normal to
the conductor changes the angle of attack, so an ideal deposit in a parallel
gale stays stable. The band sits higher than the aeolian band in
``hazards.wind_fatigue``: galloping needs real wind.

**Amplitude is a span property; contact is a spacing property.** The same
instability produces centimetres on a short taut span and metres on a long
slack one, and whether that closes on the next phase depends on conductor
spacing.

Onset is deliberately **multiplicative** in instability, wind window and ice
presence - any one missing and there is no galloping - while the
favorability column stays **additive**, so the output carries both a
near-miss diagnostic and a probability that correctly reads zero.

Foundation delegations
----------------------

- ``energy_balance.mean_temperature`` / ``diurnal_range``
- ``phase.near_freezing_support``              - wet-growth regime
- ``terrain.wind_shelter``
- ``temporal.rolling.*`` / ``temporal.panels`` - windows + execution
- ``climatology.*``                           - clim / anomaly / percentile

Kept local: the ice eccentricity, the Den Hartog stability margin, the
crosswind component and excitation window, the onset gate, the amplitude and
phase-contact risk, the favorability composite and the final index.
"""

from hazard_platform.hazards.galloping.pipeline import GallopingHazardPipeline

__all__ = ["GallopingHazardPipeline"]
