"""Tropical Cyclone hazard model.

Scores the exposure of a cell to Atlantic tropical cyclones from NOAA's
HURDAT2 best-track archive: the wind a storm actually delivered there, how
long it lasted, and whether the cell sits where surge could reach.

What makes this hazard different from the other sixteen
--------------------------------------------------------
**The forcing is an event catalog, not a weather field.** Every other hazard
reads a met value for each cell on each day. A cyclone touches a given cell
on a handful of days a decade, so over 99 % of the output is exactly zero -
which is why the quiet-day gate in :func:`kernels.hazard_index` is a hard
zero rather than a sigmoid floor, and why the composite is gated on the wind
before normalisation.

**The wind comes from reported radii, not from a vortex fit.** HURDAT2 gives
the radial extent of the 34, 50 and 64 kt winds in each quadrant, so the
field at a cell is an interpolation of the observation. Peak intensity alone
ranks storms badly for exposure: Michael 2018 reached 140 kt with a 400 nm
34 kt radius while Sandy 2012 managed 100 kt with 530 nm, so a Vmax-only
hazard puts Michael far above Sandy for a New Jersey asset, which is
backwards.

Verified against the record before any of this was built: the field returns
Sandy at Atlantic City 70 kt against a 70 kt landfall just north of there,
Michael at Panama City 101 kt against 140 kt at Mexico Beach 40 km east, and
Katrina at New Orleans 82 kt, with Houston, Atlanta and Miami all correctly
far-field.

Validate it on severity, not occurrence
---------------------------------------
Measured over 1,110 counties in 16 states, 2012-2020:

- against Storm Events TC **occurrence**, the radii field scores AUC 0.9688
  and a bare distance-to-centre scores **0.9693** - the field adds nothing,
  because an occurrence label has no magnitude and both predictors answer
  "was the storm close". That 0.98 is also near-tautological, since an event
  is recorded BECAUSE a cyclone was there and the catalog says where it was.
- against reported property **damage**, the field scores Spearman +0.324 and
  distance +0.097. The radii carry 3.3x the information.

So the composite weights in :class:`config.HazardIndexConfig` are hand-chosen
and unvalidated AS A SET, and ``examples/validate_tropical_cyclone.py``
exists to test whether they beat the wind term alone. Four composites in this
platform already fail that test; this one does not get to skip it.

What this model does not do
---------------------------
- **No rainfall.** Cyclones flood, and gridMET precipitation scores AUC 0.939
  on TC days - higher than the wind field. Including it would let it dominate
  and the result would rank rainfall, which ``flood`` already models from the
  same input. The compounding is real and deliberately left across two
  hazards rather than double-counted inside one.
- **No surge height.** ``surge_exposure`` says whether surge could plausibly
  reach a cell, from elevation, coast distance and wind direction. A real
  surge needs a hydrodynamic model over bathymetry; a shallow shelf or a
  funnelling bay can treble what this term scores identically.
- **No recovery, and no asset state.** Two hurricanes a fortnight apart are
  worse than one and this model does not say so; see
  :class:`config.TropicalCycloneHazardModelConfig` for why that is an answer
  rather than an omission.
- **Atlantic only.** HURDAT2's Atlantic file covers the Atlantic, Caribbean
  and Gulf. Pacific-facing cells get no storms at all, which reads as safety
  and is absence of data.
"""

from hazard_platform.hazards.tropical_cyclone.config import (
    TropicalCycloneHazardModelConfig,
)
from hazard_platform.hazards.tropical_cyclone.pipeline import (
    TropicalCycloneHazardPipeline,
)
from hazard_platform.hazards.tropical_cyclone.schemas import (
    HAZARD_DAILY_TROPICAL_CYCLONE,
)

__all__ = [
    "HAZARD_DAILY_TROPICAL_CYCLONE",
    "TropicalCycloneHazardModelConfig",
    "TropicalCycloneHazardPipeline",
]
