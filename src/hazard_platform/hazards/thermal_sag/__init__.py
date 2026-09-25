"""Thermal Sag Support hazard model.

Foundation-consuming Phase-E hazard and a **support** model: it takes the
Wind hazard's gold output alongside meteorology and scores loss of ground
clearance as conductors heat, elongate and sag.

Not the Thermal Stress hazard
-----------------------------

``hazards.thermal`` scores *air*-temperature exposure - degree days,
hot-day counts, anomalies, chronic cycling on equipment. It never computes
a conductor temperature, and for sag that is the only temperature that
matters.

**A conductor is not at air temperature.** Its steady state is a heat
balance - Joule heating plus absorbed sunlight against convective and
radiative loss - and under load on a calm sunny day it runs 30-50 C above
ambient. Two consequences a model keyed on air temperature cannot reach:

**Wind is protective, and convective cooling is steeply nonlinear at the
low end.** Dead calm to 1 m/s removes far more heat than 5 to 6 m/s, so the
dangerous regime is *near-calm*. In the implemented model a 40 C afternoon
with a 5 m/s breeze gives a 66 C conductor, while a 33 C afternoon at
0.3 m/s gives 102 C - a cooler day producing a much hotter conductor. The
hottest air temperature of a year is routinely not the worst sag day.

That makes this the platform's **third distinct sign on wind**, and the
three sit next to each other:

- ``hazards.wind`` - wind is the hazard; more is worse, monotonically.
- ``hazards.wind_fatigue`` - a *moderate* steady breeze is the hazard;
  gales are harmless because they are turbulent.
- this model - wind is **protective**; calm is the hazard.

So "take the largest available wind column" is wrong in three different
ways across the three, which is why each names its speed source explicitly.

**Clearance violation is a threshold on geometry, not on temperature.** Sag
grows with span length while the clearance budget does not, so the same
conductor temperature is harmless on a short high span and a violation on a
long low one. Ranking cells by temperature alone mis-orders them, which is
why the model carries span, attachment height and design clearance.

Solving the balance
-------------------

The heat balance is implicit - both cooling terms and the Joule term depend
on the temperature being solved for. It is resolved by fixed-point
iteration, which is an *inner* solve at each timestep rather than a
recursion through time, so the pipeline stays a single vectorized pass with
no day loop. The residual is emitted as a column so convergence can be
checked rather than assumed.

Foundation delegations
----------------------

- ``energy_balance.mean_temperature`` / ``diurnal_range``
  / ``net_radiation_proxy``
- ``terrain.roughness_length``
- ``temporal.rolling.*`` / ``temporal.panels`` - windows + execution
- ``climatology.*``                           - clim / anomaly / percentile

Kept local: the IEEE-738-shaped convective, radiative, solar and Joule
terms, the wind-direction cooling factor, the fixed-point temperature
solve, the thermal elongation, the catenary sag, the ground clearance and
margin, the violation risk, the favorability composite and the final index.
"""

from hazard_platform.hazards.thermal_sag.pipeline import ThermalSagHazardPipeline

__all__ = ["ThermalSagHazardPipeline"]
