# User guide

Driving `hzrd`: the pipeline, the kernels, configuration and validation.
Physics is in [theory.md](theory.md).

---

## 1. Three ways to use it

| Level | What you get | When |
|---|---|---|
| **Kernels** | pure NumPy functions, one hazard at a time | calibration, research, embedding |
| **State runner** | the full chain for a territory | production, backfills |
| **CLI** | mock generation, ETL, data dictionary | operations, onboarding |

Most analytical work belongs at the kernel level. The pipeline exists to run
the same functions over a territory at scale.

---

## 2. Kernels

Each hazard package exposes `kernels` (pure functions), `config` (typed
parameters), `schemas` (table contracts) and `pipeline` (the gridded driver).

```python
from hazard_platform.hazards.galloping import kernels as g

e = g.ice_eccentricity(t_air_c=t, wind_mps=u)        # ice *shape*, not mass
margin = g.den_hartog_margin(drag=1.0, eccentricity=e, load=ice_load)
unstable = margin < 0
```

Kernels validate their inputs and raise on out-of-range values rather than
producing a plausible number from nonsense. They are deliberately free of I/O
so they can be tested against analytic limits.

### Available hazards

| Package | Models |
|---|---|
| `wind`, `wind_fatigue` | static loading; aeolian vibration |
| `ice`, `snow`, `snow_shedding` | glaze accretion; wet snow; shedding events |
| `galloping` | aeroelastic instability from eccentric ice |
| `thermal`, `thermal_sag` | thermal stress; conductor temperature and sag |
| `line_slap_support` | phase-to-phase contact |
| `corrosion`, `salt_spray` | time of wetness; marine aerosol |
| `drought`, `soil`, `wet_dry`, `frost_heave` | moisture and foundation processes |
| `flood`, `tropical_cyclone` | runoff support; cyclone exposure |

---

## 3. The pipeline

```bash
python -m hazard_platform.orchestration.state_runner --state RI
```

```python
from hazard_platform.orchestration.state_runner import run_one_state
run_one_state("RI")
```

Stages: **acquire** sources → **harmonize** to the common grid and calendar →
**derive** terrain → **compute** hazards → **write** gold tables.

Terrain derivatives are computed on padded tiles over a nearest-land fill,
then trimmed — the halo prevents tile seams reading as scarps, and the fill
prevents shorelines doing the same.

---

## 4. CLI

```bash
hazard-platform --help

hazard-platform generate-mocks \
  --domain-config configs/domain/ri.yaml \
  --catalog-config configs/catalog/local.yaml \
  --output-dir ./output

hazard-platform run-etl \
  --domain-config  configs/domain/ri.yaml \
  --bronze-config  configs/etl/bronze.yaml \
  --silver-config  configs/etl/silver.yaml \
  --gold-config    configs/etl/gold.yaml \
  --catalog-config configs/catalog/local.yaml

hazard-platform data-dictionary
```

`generate-mocks` produces synthetic forcing with the right shape and schema,
so the pipeline can be exercised end to end without source credentials — the
fastest way to confirm an environment is correct.

---

## 5. Configuration

```yaml
# configs/hazards/ice_model.yaml  (abridged)
phase:
  snow_threshold_c: -1.0
  rain_threshold_c:  2.5
accretion:
  collection_efficiency: 0.85
  wind_exponent: 1.0
normalization:
  cap_mm: 25.0
```

Three rules:

1. **Parameters are calibration inputs.** Shipped values are starting points.
2. **Normalization caps are editorial.** They set what "1.0" means for a
   hazard and must be stable across a study, or indices are not comparable.
3. **Changing a parameter changes every historical index.** Version the
   configuration with the outputs it produced.

---

## 6. Validation

```bash
pytest tests/unit -q
python examples/validate_physics_conformance.py
```

The conformance suite checks kernels against analytic limits and published
behavior — heat-balance convergence, $\sqrt{\mathrm{AFI}}$ frost scaling,
whitecap threshold and monotonicity, continuity of phase partitioning, sign
change of the Den Hartog margin. Agreement with a previous version of the
same code is not validation and is not counted as such.

---

## 7. Outputs

Gold tables are keyed by `(cell_id, date, hazard)` with the index and its
components. Components are retained deliberately: an index of 0.8 is only
actionable if you can see whether it came from wind, ice or temperature.

Rendered dashboards (`examples/demo_outputs/`) are **regenerable artifacts**
and are not committed — run the example scripts to produce them.

---

## 8. Scale and cost

Spark-based, so the work distributes by partition. In practice:

- **Terrain derivatives** dominate the first run for a territory and are
  cacheable — they do not change between weather vintages.
- **Hazard kernels** are elementwise over cell × day and scale linearly.
- **Source acquisition** is usually the wall-clock bottleneck, and is the
  stage worth caching aggressively.

---

## Common pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| Indices saturate at 1.0 | Normalization cap too low | Raise the cap; recompute the whole study |
| Wet-snow hazard looks wrong | Temperature bias in forcing | The sticking band is 0–2 °C and unforgiving |
| Seams visible in terrain output | Unpadded tiles | Use the padded path; it exists for this |
| Frost index grows forever | Open-ended freezing index | The windowed AFI relaxes through thaws |
| Galloping flags thick symmetric ice | Treating ice as mass | Galloping is a shape problem; use eccentricity |
| Indices incomparable across runs | Parameters changed mid-study | Version configuration alongside outputs |
