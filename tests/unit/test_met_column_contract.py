"""Contract: every met column a hazard reads must be one production supplies.

Hazard pipelines read met inputs by name with a fallback default, so a name
mismatch is **silent**: the pipeline runs, the column is absent, and a
constant stands in for real weather. Nothing fails, nothing warns, and the
output looks plausible.

Two defects of exactly this shape were live in the platform:

* Flood, Frost Heave, Salt Spray and Wet-Dry read ``relative_humidity_pct``,
  a name nothing produces - the canonical column is
  ``relative_humidity_mean_pct``. All four ran on a constant 75 % humidity
  through ``orchestration.state_runner``. Humidity is not peripheral for two
  of them: it drives time-of-wetness, which gates Wet-Dry's wetness term and
  Salt Spray's flashover term.
* Flood read ``solar_radiation_wm2`` where the canonical name is
  ``radiation_wm2``, so its SNOWMELT ran on a constant 200 W/m2.

The first test below is the guard that would have caught both on the day they
were written. The rest pin the resolution behaviour and prove the inputs are
now actually live, so a revert to a constant default fails loudly.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from hazard_platform.hazards import met_columns
from hazard_platform.hazards.flood.pipeline import FloodHazardPipeline
from hazard_platform.hazards.frost_heave.pipeline import FrostHeaveHazardPipeline
from hazard_platform.hazards.salt_spray.pipeline import SaltSprayHazardPipeline
from hazard_platform.hazards.wet_dry.pipeline import WetDryHazardPipeline
from hazard_platform.sources.gridmet import GRIDMET_VARIABLES
from tests.unit.test_hazard_panel_equivalence import (
    _frost_heave_support,
    _grid,
    _met,
    _salt_spray_support,
    _wet_dry_support,
)

#: What a production met frame actually carries: every gridMET variable the
#: reader maps, plus the two means it derives.
PRODUCTION_MET_COLUMNS = {c for c, _ in GRIDMET_VARIABLES.values()} | {
    "temperature_mean_c",
    "relative_humidity_mean_pct",
}

#: Spatial identity columns read through the same accessor in some pipelines.
#: They come from the grid join, not from the met source.
SPATIAL_COLUMNS = frozenset({
    "grid_cell_id", "h3_res7", "h3_res8", "centroid_lat", "centroid_lon",
})

_ACCESSOR = re.compile(r'(?:_met|_col)\(\s*"([a-z_0-9]+)"')
_PIPELINES = sorted(
    Path("src/hazard_platform/hazards").glob("*/*pipeline.py"),
)


def _hazard_id(path: Path) -> str:
    return path.parent.name


@pytest.mark.unit
@pytest.mark.parametrize("path", _PIPELINES, ids=_hazard_id)
def test_every_literal_met_column_exists_in_production(path: Path) -> None:
    """A literal column name must be one the production met frame has.

    A pipeline needing an alias should pass one of the canonical-first tuples
    in :mod:`hazards.met_columns` instead of a bare string, which is what
    makes this assertion safe to state absolutely.
    """
    literals = set(_ACCESSOR.findall(path.read_text())) - SPATIAL_COLUMNS
    unknown = sorted(literals - PRODUCTION_MET_COLUMNS)
    assert not unknown, (
        f"{_hazard_id(path)} reads met column(s) nothing produces: {unknown}. "
        f"A silent default will stand in for real weather. Either use the "
        f"canonical name or add an alias tuple to hazards.met_columns."
    )


@pytest.mark.unit
def test_every_manifest_met_parameter_is_a_production_column() -> None:
    """Sensitivity manifests must name canonical production columns too.

    A manifest parameter is only a real driver if perturbing its column
    reaches the pipeline, and ``KeyDriverAnalysis`` skips a column it cannot
    find rather than failing - so a stale name here is silent in exactly the
    same way as a stale name in a pipeline.

    This guard exists because fixing the pipelines *created* this defect: the
    pipelines began resolving ``relative_humidity_mean_pct`` first while three
    manifests still said ``relative_humidity_pct``, so the sweep perturbed a
    column the pipeline no longer read and the humidity driver went to exactly
    0.0 for flood, wet_dry and salt_spray. Galloping had the same problem with
    ``temperature_c``. Both are now canonical, and the rule is absolute: a
    manifest never names a legacy alias.
    """
    from hazard_platform.sensitivity.parameters import ALL_MANIFESTS

    offenders = {}
    for key, manifest in ALL_MANIFESTS.items():
        bad = [
            p.name for p in manifest.parameters
            if p.source == "met" and p.name not in PRODUCTION_MET_COLUMNS
        ]
        if bad:
            offenders[key] = bad
    assert not offenders, (
        f"manifest met parameters that no production frame supplies: "
        f"{offenders}. A perturbation of these never reaches the pipeline, so "
        f"the driver silently reads as zero."
    )


@pytest.mark.unit
def test_analytical_symbols_still_match_their_manifests() -> None:
    """Renaming a manifest parameter must not orphan an analytical symbol.

    ``symbols`` keys are looked up in the manifest baseline by name, so a
    rename on one side alone raises at evaluation time rather than here -
    this keeps the failure at the contract instead.
    """
    from hazard_platform.sensitivity.analytical import ANALYTICAL_MODELS
    from hazard_platform.sensitivity.parameters import ALL_MANIFESTS

    for key, model in ANALYTICAL_MODELS.items():
        names = {p.name for p in ALL_MANIFESTS[key].parameters}
        orphans = sorted(set(model.symbols) - names)
        assert not orphans, f"{key}: analytical symbols not in manifest: {orphans}"


@pytest.mark.unit
class TestAliasResolution:
    def test_canonical_name_wins_when_both_are_present(self) -> None:
        got = met_columns.first_present(
            met_columns.RELATIVE_HUMIDITY,
            ["relative_humidity_pct", "relative_humidity_mean_pct"],
        )
        assert got == "relative_humidity_mean_pct"

    def test_legacy_name_is_still_accepted_alone(self) -> None:
        """Several hazard tests supply the legacy name; they must keep working."""
        got = met_columns.first_present(
            met_columns.RELATIVE_HUMIDITY, ["relative_humidity_pct"],
        )
        assert got == "relative_humidity_pct"

    def test_missing_resolves_to_none_so_the_caller_can_default(self) -> None:
        assert met_columns.first_present(
            met_columns.RELATIVE_HUMIDITY, ["temperature_mean_c"],
        ) is None

    def test_a_plain_string_needs_no_branching_at_the_call_site(self) -> None:
        assert met_columns.first_present(
            "precipitation_mm", ["precipitation_mm"],
        ) == "precipitation_mm"

    @pytest.mark.parametrize(
        "alias", [
            met_columns.RELATIVE_HUMIDITY,
            met_columns.MEAN_TEMPERATURE,
            met_columns.SOLAR_RADIATION,
        ],
    )
    def test_the_canonical_entry_is_first_and_is_a_production_column(
        self, alias,
    ) -> None:
        """Order is the whole mechanism, so pin it."""
        assert alias[0] in PRODUCTION_MET_COLUMNS
        for legacy in alias[1:]:
            assert legacy not in PRODUCTION_MET_COLUMNS


def _flood_support(n_cells: int):
    support = _grid(n_cells)
    support["elevation_m"] = np.linspace(5.0, 180.0, n_cells)
    support["reference_elevation_m"] = 90.0
    support["slope_deg"] = np.linspace(0.4, 22.0, n_cells)
    support["flow_accumulation"] = np.linspace(180.0, 4.0, n_cells)
    support["hsg"] = "B"
    support["awc_mm"] = np.linspace(200.0, 60.0, n_cells)
    return support


HUMIDITY_CONSUMERS = {
    "flood": (
        "flood_hazard_index",
        lambda met: FloodHazardPipeline().run(met, _flood_support(4)),
    ),
    "frost_heave": (
        "frost_heave_hazard_index",
        lambda met: FrostHeaveHazardPipeline().run(
            met, _frost_heave_support(4),
        ),
    ),
    "salt_spray": (
        "salt_spray_hazard_index",
        lambda met: SaltSprayHazardPipeline().run(met, _salt_spray_support(4)),
    ),
    "wet_dry": (
        "wet_dry_hazard_index",
        lambda met: WetDryHazardPipeline().run(met, _wet_dry_support(4)),
    ),
}


@pytest.mark.unit
@pytest.mark.parametrize("name", sorted(HUMIDITY_CONSUMERS))
def test_humidity_is_a_live_input_not_a_constant(name) -> None:
    """The hazard must respond to the canonical humidity column.

    Comparing against the frame with that column *hidden* reproduces the old
    behaviour exactly - the 75 % default - so this fails if the canonical
    name stops resolving. Measured differences at the time of the fix: mean
    |delta| 0.016 for salt_spray and 0.014 for wet_dry, and up to 0.15 on
    individual flood days, where humidity flips the rain/snow phase split.
    """
    col, run = HUMIDITY_CONSUMERS[name]
    met = _met(4, 120)
    hidden = met.rename(columns={"relative_humidity_mean_pct": "_hidden_rh"})
    live = run(met)
    constant = run(hidden)
    key = ["h3_index_res9", "date"]
    merged = live[[*key, col]].merge(
        constant[[*key, col]], on=key, suffixes=("_live", "_const"),
    )
    delta = (merged[f"{col}_live"] - merged[f"{col}_const"]).abs()
    assert delta.max() > 1e-6, (
        f"{name}: hiding relative_humidity_mean_pct changed nothing, so the "
        f"hazard is not reading it - it is running on the constant default"
    )


@pytest.mark.unit
def test_flood_radiation_is_a_live_input_not_a_constant() -> None:
    """Flood's snowmelt must respond to the canonical radiation column."""
    met = _met(4, 120)
    hidden = met.rename(columns={"radiation_wm2": "_hidden_rad"})
    live = FloodHazardPipeline().run(met, _flood_support(4))
    constant = FloodHazardPipeline().run(hidden, _flood_support(4))
    key = ["h3_index_res9", "date"]
    merged = live[[*key, "snowmelt_mm"]].merge(
        constant[[*key, "snowmelt_mm"]], on=key,
        suffixes=("_live", "_const"),
    )
    delta = (merged["snowmelt_mm_live"] - merged["snowmelt_mm_const"]).abs()
    assert delta.max() > 1e-6, (
        "flood snowmelt did not change when radiation was hidden, so it is "
        "running on the constant 200 W/m2 default"
    )
