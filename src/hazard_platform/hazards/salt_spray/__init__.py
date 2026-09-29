"""Salt Spray / Marine Aerosol hazard model.

Foundation-consuming Phase-E hazard and a **support** model: it takes the
Wind hazard's gold output as an input, and it emits a chloride deposition
field in the units Atmospheric Corrosion already consumes. It scores
marine-aerosol exposure for coastal utility infrastructure - insulator
contamination and flashover, hardware and conductor corrosion, galvanised
steel and fitting degradation.

What this adds over what already existed
----------------------------------------

The platform already had a salt-spray term:
``features.corrosion_support.marine_support_builder.compute_salt_spray``
is ``exp(-lambda * distance_to_coast)`` - a static geometric decay that
says a coastal cell is equally exposed every day of the year. This model
supplies the dynamics that form cannot express.

**Generation is violently nonlinear in wind.** Sea salt comes off
whitecaps, and whitecap coverage scales as roughly ``U^3.4`` (Monahan &
O'Muircheartaigh). A 25 m/s gale generates about 3600x the aerosol of a
5 m/s breeze, so a handful of days dominates a cell's annual salt budget.

**Onshore direction gates everything.** Salt only arrives if the wind
blows from the sea, so the damaging condition is the *coincidence* of
strong wind and an onshore bearing - not either alone, and not proximity
alone. A gale blowing offshore delivers nothing; a sheltered cell on a
windward shore can out-accumulate an exposed one on a lee shore. This is
the main reason distance-to-coast is a weak predictor of observed
insulator contamination.

**Rain both delivers and cleans, so the worst case is in the middle.**
Light rain scavenges aerosol onto surfaces and leaves it there on a wet,
conductive film. Heavy rain washes it off. Net surface load therefore
peaks at *moderate* rainfall, and a dry spell after an onshore blow is
more dangerous than the blow itself - a monotone reading in either
direction ranks cells wrongly.

Because generation goes as ``U^3.4``, the model prefers the Wind hazard's
site-adjusted gust speed over raw met wind; feeding 2 m met wind into a
3.4-power law materially under-predicts coastal cells. It falls back to
met wind when no wind gold is supplied, and logs that it did.

Foundation delegations
----------------------

- ``terrain.coastal_exposure`` / ``wind_shelter``
  / ``open_water_fraction_from_nlcd``
- ``moisture.wetness_indicator`` / ``time_of_wetness``
  / ``surface_retention``                      - does the salt conduct
- ``energy_balance.mean_temperature``
- ``temporal.rolling.*`` / ``temporal.panels`` - windows + execution
- ``climatology.*``                           - clim / anomaly / percentile

Salt-spray-specific physics stays in
:mod:`hazard_platform.hazards.salt_spray.kernels`: the whitecap source
function, the onshore-alignment gate, the wind-stretched inland transport,
the dry/wet deposition split, the washoff efficiency, the surface
salt-load recursion, ESDD, flashover risk, the favorability composite and
the final index.

Downstream handoff
------------------

The emitted ``chloride_dry_mg_m2_day`` / ``chloride_wet_mg_m2_day`` /
``chloride_total_mg_m2_day`` / ``chloride_concentration_mg_l`` columns
match the ``chem_df`` schema :mod:`hazard_platform.hazards.corrosion`
consumes, so this table can replace the constant chemistry stub that
currently feeds it. That rewiring is deliberately *not* done here - it
would change an existing hazard's outputs - but the interface is ready.
"""

from hazard_platform.hazards.salt_spray.pipeline import SaltSprayHazardPipeline

__all__ = ["SaltSprayHazardPipeline"]
