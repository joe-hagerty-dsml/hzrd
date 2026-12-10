"""A shipped hazard YAML may not disagree with the weights the model runs.

WHY THIS EXISTS. ``configs/hazards/*_model.yaml`` is the obvious place to
look for a hazard's composite weights, and it is where I looked first when
asked to fix frost heave's. It said ``c1_heave: 0.28``, ``c5_chronic: 0.10``
and ``c6_anomaly: 0.08``. The model runs ``0.46``, ``0.0`` and ``0.0``.

Nothing loads these files. There is no ``load_frost_heave_config``; the
hazard pipelines construct their Pydantic config classes with defaults, so
every one of these numbers had been free to rot since the day a weight
changed. Measured when this test was written: **34 divergences across 8
hazards** - every hazard the validation work corrected. ``wind`` read 0.30
for ``a_pressure`` against a shipped 1.0 after the index was reduced to one
term; ``soil`` read 0.15 for ``c_anomaly`` against a shipped 1.0; frost
heave, galloping and wet-dry still carried the chronic and anomaly weights
that were zeroed for cause; and frost heave listed ``sigmoid_scale`` and
``sigmoid_center``, which no longer exist in the config at all.

A dead file that reads as live documentation is worse than no file: it
answers the question confidently and wrongly. The directory is not
uniformly dead either - ``jobs/run_line_slap_support.py`` and
``jobs/run_snow_shedding_support.py`` do load their YAMLs - so the fix is
to hold them to the model rather than to delete them.

The test is deliberately narrow. It checks the ``hazard_index`` block,
which is where the weights live, and it checks it THREE ways: a key whose
value differs is a divergence, a key the config does not have is a
divergence, and so is a config field the YAML omits.

That third direction is not redundant. Correcting the values alone left
``ice_model.yaml`` and ``snow_model.yaml`` listing ``d1``..``d6`` as all
zero, because the one weight each of them actually runs on - ``d0_radial``
and ``d0_swe``, both 1.0 - had never been written down. A file describing
a model whose weights sum to zero is wrong in a new way, and a test that
only compares the keys present cannot see it.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "hazards"


def _index_block(path: Path) -> dict | None:
    """The ``hazard_index`` mapping in a model YAML, if it has one."""
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        return None
    # These files wrap everything in a single top-level key named for the
    # model, so unwrap one level when that is the shape.
    top = next(iter(raw.values())) if len(raw) == 1 else raw
    if not isinstance(top, dict):
        return None
    block = top.get("hazard_index")
    return block if isinstance(block, dict) else None


def _cases() -> list[tuple[str, Path]]:
    found = []
    for path in sorted(CONFIG_DIR.glob("*_model.yaml")):
        if _index_block(path) is None:
            continue
        hazard = path.stem.removesuffix("_model")
        try:
            importlib.import_module(f"hazard_platform.hazards.{hazard}.config")
        except ModuleNotFoundError:
            # The YAML's name does not map to a hazard config module. Not a
            # divergence; there is nothing to disagree with.
            continue
        found.append((hazard, path))
    return found


CASES = _cases()


def test_there_are_hazard_yamls_to_check() -> None:
    """Guard the guard.

    If the glob stops matching - a rename, a move, a changed shape - every
    parametrised case below silently vanishes and this file reports success
    while checking nothing. That failure mode has already happened four
    times in this work, so the count is asserted rather than assumed.
    """
    assert len(CASES) >= 7, (
        f"expected at least 7 hazard model YAMLs with a hazard_index block, "
        f"found {len(CASES)}: {[h for h, _ in CASES]}"
    )


@pytest.mark.parametrize(("hazard", "path"), CASES, ids=[h for h, _ in CASES])
def test_yaml_hazard_index_matches_the_shipped_config(
    hazard: str, path: Path,
) -> None:
    """Every weight in the YAML is the weight the model actually runs."""
    module = importlib.import_module(f"hazard_platform.hazards.{hazard}.config")
    cls = getattr(module, "HazardIndexConfig", None)
    if cls is None:
        pytest.skip(f"{hazard} has no HazardIndexConfig")
    shipped = cls()

    block = _index_block(path)
    divergences = []
    for key, value in block.items():
        if not hasattr(shipped, key):
            divergences.append(
                f"{key}: yaml={value!r} but the config has no such field"
            )
            continue
        got = getattr(shipped, key)
        if abs(float(got) - float(value)) > 1e-12:
            divergences.append(f"{key}: yaml={value!r} config={got!r}")

    for key, got in shipped.model_dump().items():
        if key not in block:
            divergences.append(
                f"{key}: config={got!r} but the yaml omits it entirely"
            )

    assert not divergences, (
        f"{path.name} disagrees with the weights {hazard} runs:\n  "
        + "\n  ".join(divergences)
        + "\nNothing loads this file, so it is documentation. Correct it to "
          "match the config defaults, or delete the key."
    )


@pytest.mark.unit
def test_soil_threshold_fractions_agree_across_the_two_configs() -> None:
    """The support frame and the hazard must use ONE threshold triple.

    ``compute_saturation_thresholds`` multiplied storage capacity by the
    literals 0.95, 0.65 and 0.20 while the soil pipeline read
    ``cfg.threshold`` for the same quantities. Retuning the hazard's
    ``field_capacity_fraction`` therefore left ``field_capacity_mm``
    built on the old number, with no error anywhere. Both now read a
    config, and this asserts the defaults still match so they cannot
    drift apart in silence.
    """
    from hazard_platform.features.soil_support.config import (
        SoilThresholdsConfig,
    )
    from hazard_platform.hazards.soil.config import ThresholdConfig

    feature = SoilThresholdsConfig()
    hazard = ThresholdConfig()
    for field in (
        "saturation_fraction",
        "field_capacity_fraction",
        "wilting_point_fraction",
    ):
        assert getattr(feature, field) == getattr(hazard, field), field
