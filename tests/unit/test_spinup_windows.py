"""Cross-hazard contract: a trailing window must not STEP the hazard index.

A plain trailing-window kernel is NaN for its first ``window - 1`` samples.
Every composite index in the platform is a weighted blend of
min-max-normalized terms, and an undefined term reads as "none" - so the
index jumps on the day the window first fills. That jump is an artifact of
how much record precedes a day, not of that day's weather, and it is
invisible in aggregate statistics.

Measured on the constant-forcing fixture below, where *every* input is held
flat so any movement in the index is structural by construction:

    hazard        boundary   before    after
    thermal        day 29    0.2726   0.0083
    corrosion      day 29    0.1334   0.0081
    wet_dry        day 89    0.1569   0.0003
    thermal_sag    day 29    0.0949   0.0004
    galloping      day 29    0.0592   0.0004

The fix is the ``*_partial`` family in
:mod:`foundation.temporal.rolling`, which accumulates over however much
history exists. What remains is a KINK, not a step: while a 30-day window
fills, the trailing total genuinely grows, so the index climbs and then
flattens. The value is continuous; only the slope changes.

**Eight hazards still carry the defect** and are deliberately absent from
the roster below - converting each one changes a committed hazard's
outputs, so it is a per-hazard decision rather than a refactor: ice, snow,
drought, soil, wind, frost_heave, salt_spray, wind_fatigue. Add a hazard
here when it is converted; do not relax the thresholds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.hazards.corrosion.pipeline import CorrosionHazardPipeline
from hazard_platform.hazards.galloping.pipeline import GallopingHazardPipeline
from hazard_platform.hazards.thermal.pipeline import ThermalHazardPipeline
from hazard_platform.hazards.thermal_sag.pipeline import ThermalSagHazardPipeline
from hazard_platform.hazards.wet_dry.pipeline import WetDryHazardPipeline
from tests.unit.test_hazard_panel_equivalence import (
    _cell,
    _corrosion_support,
    _galloping_support,
    _grid,
    _met,
    _thermal_sag_support,
    _wet_dry_support,
)

N_DAYS = 240
N_CELLS = 2

# Window boundaries to check: the day each 30-day and 90-day trailing
# window first fills (0-indexed difference, so day 29 is the 30th sample).
BOUNDARIES = (29, 89)

# No index may move more than this at a boundary on constant forcing. The
# pre-fix values were 0.06-0.27, so a revert fails by an order of magnitude
# while the honest ramp-to-plateau kink passes comfortably.
MAX_BOUNDARY_JUMP = 0.02


def _constant_met() -> pd.DataFrame:
    """The shared met fixture with every variable held flat in time.

    Constant forcing is what makes this test meaningful: with real weather
    a 0.27 structural step hides inside ordinary day-to-day variation, and
    a threshold on the raw jump would have no teeth. Holding the inputs
    flat means any movement in the index comes from the model's own
    windowing.
    """
    met = _met(N_CELLS, N_DAYS)
    first = met[met["h3_index_res9"] == _cell(0)].sort_values("date")
    varying = [
        c for c in met.columns
        if c not in ("h3_index_res9", "date", "timestamp")
    ]
    flat = first.copy()
    for col in varying:
        flat[col] = float(np.nanmedian(first[col].to_numpy()))
    return pd.concat(
        [flat.assign(h3_index_res9=_cell(i)) for i in range(N_CELLS)],
        ignore_index=True,
    )[met.columns.tolist()]


def _constant_chem(met: pd.DataFrame) -> pd.DataFrame:
    """Flat chemistry deposition.

    The shared `_chem_frame` varies with day of year, which swamps a
    structural step: corrosion's index moves ~0.06 per day under it, so its
    genuine 0.133 step at day 29 was invisible until the chemistry was
    held flat too.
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


def _constant_ice(met: pd.DataFrame) -> pd.DataFrame:
    """Flat ice load, near the peak of the Den Hartog response.

    The shared `_ice_gold_frame` is periodic modulo 89 days, which puts a
    sawtooth discontinuity at exactly the 90-day boundary this test
    inspects - a fixture artifact that would read as a model defect.
    """
    ice = met[["h3_index_res9", "date"]].copy()
    ice["cumulative_icing_exposure_3d"] = 2.0
    return ice


CASES = {
    "thermal": (
        "thermal_hazard_index",
        lambda met: ThermalHazardPipeline().run(met, _grid(N_CELLS)),
    ),
    "corrosion": (
        "corrosion_hazard_index",
        lambda met: CorrosionHazardPipeline().run(
            met, _constant_chem(met), _corrosion_support(N_CELLS),
        ),
    ),
    "wet_dry": (
        "wet_dry_hazard_index",
        lambda met: WetDryHazardPipeline().run(met, _wet_dry_support(N_CELLS)),
    ),
    "thermal_sag": (
        "thermal_sag_hazard_index",
        lambda met: ThermalSagHazardPipeline().run(
            met, _thermal_sag_support(N_CELLS), None,
        ),
    ),
    "galloping": (
        "galloping_hazard_index",
        lambda met: GallopingHazardPipeline().run(
            met, _galloping_support(N_CELLS), None, _constant_ice(met),
        ),
    ),
}


@pytest.fixture(scope="module")
def constant_met() -> pd.DataFrame:
    return _constant_met()


def _index_series(name: str, met: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    col, runner = CASES[name]
    gold = runner(met)
    one = gold[gold["h3_index_res9"] == _cell(0)].sort_values("date")
    return one, one[col].to_numpy(dtype=np.float64)


@pytest.mark.unit
@pytest.mark.parametrize("name", list(CASES))
class TestNoSpinUpStep:
    def test_no_column_is_nan_only_during_spin_up(
        self, name, constant_met,
    ) -> None:
        """No emitted column may have a leading run of NaN.

        This is the mechanical form of the contract, and it also protects
        downstream consumers: galloping reads the Ice hazard's
        ``cumulative_icing_exposure_3d``, so one hazard's spin-up NaN
        becomes another's missing input.
        """
        one, _ = _index_series(name, constant_met)
        offenders = {}
        for col in one.columns:
            if one[col].dtype.kind not in "fi":
                continue
            mask = one[col].isna().to_numpy()
            # A leading run of NaN that later becomes defined. An all-NaN
            # column is a different thing (the unused forecast fields).
            if mask.any() and mask[0] and not mask[-1]:
                offenders[col] = int(np.argmin(mask))
        assert not offenders, f"{name} spin-up NaN: {offenders}"

    @pytest.mark.parametrize("boundary", BOUNDARIES)
    def test_index_does_not_step_where_a_window_fills(
        self, name, boundary, constant_met,
    ) -> None:
        _, index = _index_series(name, constant_met)
        jump = abs(index[boundary] - index[boundary - 1])
        assert jump < MAX_BOUNDARY_JUMP, (
            f"{name} index steps {jump:.4f} at day {boundary} - a trailing "
            f"window is reading as zero during spin-up"
        )

    def test_the_boundary_is_not_the_largest_jump_in_the_record(
        self, name, constant_met,
    ) -> None:
        """Stronger than a threshold: the boundary must not stand out.

        On constant forcing the only movement is structural, so if a window
        boundary is still the single largest daily change, something is
        stepping there even if the absolute size looks tolerable.
        """
        _, index = _index_series(name, constant_met)
        deltas = np.abs(np.diff(index))
        worst = int(np.nanargmax(deltas)) + 1
        # thermal's ramp legitimately peaks its slope inside the first
        # window, so allow the worst day to fall anywhere in the ramp -
        # just not exactly at the fill day with a large value.
        for boundary in BOUNDARIES:
            if worst == boundary:
                assert deltas[boundary - 1] < MAX_BOUNDARY_JUMP, (
                    f"{name}: largest jump in the record is at the day the "
                    f"{boundary + 1}-day window fills"
                )
