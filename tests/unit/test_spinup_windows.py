"""Cross-hazard contract: a trailing window must not STEP the hazard index.

A plain trailing-window kernel is NaN for its first ``window - 1`` samples.
Every composite index in the platform is a weighted blend of
min-max-normalized terms, and an undefined term reads as "none" - so the
index jumps on the day the window first fills. That jump is an artifact of
how much record precedes a day, not of that day's weather, and it is
invisible in aggregate statistics. Measured on the constant-forcing fixture
below, the pre-fix jumps ran from 0.02 (wind) to 0.27 (thermal).

The fix is the ``*_partial`` family in :mod:`foundation.temporal.rolling`,
which accumulates over however much history exists. All thirteen hazards in
the panel roster now use it.

Three hazards are outside that roster and are NOT covered here: ``flood``,
``snow_shedding`` and ``line_slap``. Flood was measured and its index does
*not* step - under constant forcing it is flat to 1e-6 - but seven of its
emitted columns are still NaN through spin-up
(``antecedent_precipitation_3d/7d/30d``, ``saturation_persistence``,
``water_input_3d/7d``, ``peak_water_input_7d``), which matters to anything
downstream that reads them. The two support models still call the plain
kernels throughout. Converting them is a separate decision.

WHAT REMAINS IS A RAMP, NOT A STEP, and that is what these tests assert.
While a window fills, the trailing aggregate genuinely grows, so the index
climbs and then flattens - a slope change, with the value continuous. A
7-day window ramps over seven days at roughly a seventh of its range per
day, so ice and snow legitimately move ~0.04 per day early on. An absolute
threshold cannot tell that ramp from a step; the ratio of the boundary jump
to the jumps immediately preceding it can, and is what
:meth:`TestNoSpinUpStep.test_boundary_jump_is_not_an_outlier` uses. A step
shows up as a large ratio (before the fix the preceding days were flat, so
the ratio was unbounded); a ramp shows up as ~1.0.

The local comparison is also deliberately immune to a *different* and
pre-existing artifact this suite does not police: monthly climatology
z-scores sawtooth at month boundaries for any driver that genuinely trends
(soil moisture converging toward equilibrium, salt load accumulating). That
is a property of a short-record monthly climatology, not of spin-up windows,
and days 30 and 90 sit close enough to month boundaries that a global
"largest jump" test would blame the wrong thing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.unit.test_hazard_panel_equivalence import CASES as PANEL_CASES
from tests.unit.test_hazard_panel_equivalence import _cell, _met

N_DAYS = 240
N_CELLS = 2

# The day each trailing window this platform uses first fills, 1-indexed:
# 3-day and 7-day short windows, then 30, 90 and 180.
BOUNDARIES = (3, 7, 30, 90, 180)

# A boundary jump may not exceed this multiple of the jumps immediately
# before it. 1.0 is a pure ramp; the pre-fix steps were unbounded.
MAX_OUTLIER_RATIO = 3.0

# Below this, a jump is numerical noise and the ratio is meaningless.
NOISE_FLOOR = 1e-4


def _flat_met() -> pd.DataFrame:
    """The shared met fixture with every variable held flat in time.

    Constant forcing is what makes these tests meaningful: under real
    weather a 0.27 structural step hides inside ordinary day-to-day
    variation, and any threshold on the raw jump would have no teeth.
    """
    met = _met(N_CELLS, N_DAYS)
    first = met[met["h3_index_res9"] == _cell(0)].sort_values("date")
    varying = [
        c for c in met.columns
        if c not in ("h3_index_res9", "date", "timestamp")
    ]
    flat = first.copy()
    for col in varying:
        if flat[col].dtype.kind in "fi":
            flat[col] = float(np.nanmedian(first[col].to_numpy()))
    return pd.concat(
        [flat.assign(h3_index_res9=_cell(i)) for i in range(N_CELLS)],
        ignore_index=True,
    )[met.columns.tolist()]


def _flat_chem(met: pd.DataFrame) -> pd.DataFrame:
    """Flat chemistry deposition.

    The shared ``_chem_frame`` varies with day of year, which swamps a
    structural step: corrosion's index moved ~0.06 per day under it, so its
    genuine 0.133 step at day 30 was invisible until the chemistry was held
    flat too.
    """
    chem = met[["h3_index_res9", "date"]].copy()
    for col, value in (
        ("chloride_dry_mg_m2_day", 1.0),
        ("chloride_wet_mg_m2_day", 0.5),
        ("chloride_total_mg_m2_day", 1.5),
        ("chloride_concentration_mg_l", 3.0),
        ("sulfur_dry_mg_m2_day", 0.4),
        ("sulfur_nitrogen_wet_mg_m2_day", 0.2),
    ):
        chem[col] = value
    return chem


def _flat_ice(met: pd.DataFrame) -> pd.DataFrame:
    """Flat ice load, near the peak of the Den Hartog response.

    The shared ``_ice_gold_frame`` is periodic modulo 89 days, which puts a
    sawtooth on exactly the 90-day boundary under inspection - a fixture
    artifact that reads as a model defect.
    """
    ice = met[["h3_index_res9", "date"]].copy()
    ice["cumulative_icing_exposure_3d"] = 2.0
    return ice


# Every panelized hazard is covered; the roster is derived from the panel
# suite so a new hazard cannot quietly skip this contract.
CASE_BY_NAME = {c.name: c for c in PANEL_CASES}
HAZARDS = tuple(CASE_BY_NAME)


@pytest.fixture(scope="module")
def flat_met() -> pd.DataFrame:
    return _flat_met()


@pytest.fixture(scope="module")
def golds(flat_met) -> dict[str, pd.DataFrame]:
    """One gold frame per hazard on the flat fixture, built once."""
    out = {}
    for name, case in CASE_BY_NAME.items():
        support = case.support(N_CELLS)
        if name == "corrosion":
            gold = case.pipeline().run(flat_met, _flat_chem(flat_met), support)
        elif name == "galloping":
            gold = case.pipeline().run(
                flat_met, support, None, _flat_ice(flat_met),
            )
        elif case.runner is not None:
            gold = case.runner(case.pipeline(), flat_met, support)
        else:
            gold = case.pipeline().run(flat_met, support)
        out[name] = (
            gold[gold["h3_index_res9"] == _cell(0)]
            .sort_values("date")
            .reset_index(drop=True)
        )
    return out


@pytest.mark.unit
@pytest.mark.parametrize("name", HAZARDS)
class TestNoSpinUpStep:
    def test_no_column_is_nan_only_during_spin_up(self, name, golds) -> None:
        """No emitted column may have a leading run of NaN.

        The mechanical form of the contract. It also protects downstream
        consumers: galloping reads the Ice hazard's
        ``cumulative_icing_exposure_3d``, so one hazard's spin-up NaN
        becomes another's missing input.
        """
        one = golds[name]
        offenders = {}
        for col in one.columns:
            if one[col].dtype.kind not in "fi":
                continue
            mask = one[col].isna().to_numpy()
            # A leading run that later becomes defined. An all-NaN column is
            # a different thing (the unused forecast fields).
            if mask.any() and mask[0] and not mask[-1]:
                offenders[col] = int(np.argmin(mask))
        assert not offenders, f"{name} spin-up NaN: {offenders}"

    @pytest.mark.parametrize("boundary", BOUNDARIES)
    def test_boundary_jump_is_not_an_outlier(
        self, name, boundary, golds,
    ) -> None:
        """The day a window fills must look like its neighbours.

        Compared locally rather than against an absolute bound, because a
        short window legitimately ramps steeply - and compared to the days
        *before* the boundary, which are inside the ramp.
        """
        case = CASE_BY_NAME[name]
        index = golds[name][case.domain_normalized[0]].to_numpy(dtype=float)
        deltas = np.abs(np.diff(index))
        at = deltas[boundary - 2]
        if at < NOISE_FLOOR:
            return
        preceding = deltas[max(0, boundary - 8):boundary - 2]
        local = float(np.nanmedian(preceding)) if len(preceding) else np.nan
        assert local > 0 and at / local < MAX_OUTLIER_RATIO, (
            f"{name}: index moves {at:.4f} on the day the {boundary}-day "
            f"window fills against {local:.4f} on the preceding days "
            f"({at / local if local else float('inf'):.1f}x) - a trailing "
            f"window is reading as zero during spin-up"
        )

    def test_index_is_finite_from_the_first_day(self, name, golds) -> None:
        case = CASE_BY_NAME[name]
        index = golds[name][case.domain_normalized[0]].to_numpy(dtype=float)
        assert np.isfinite(index).all(), f"{name}: non-finite hazard index"
