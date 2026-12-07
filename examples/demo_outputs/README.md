# demo_outputs — read this before deleting anything here

This directory holds two kinds of file, and they are not interchangeable.

## 1. Evidence the code READS at run time — tracked, do not delete

`src/hazard_platform/validation/tiers.py` resolves every hazard's validation
tier by reading files from this directory. They are declared in `tiers.EVIDENCE`
as paths, and the tier is computed from their contents:

| file | what it carries |
| --- | --- |
| `<hazard>_validation/scores.csv` | model vs rival on a blocked statistic |
| `<hazard>_validation/resolution.csv` | the paired cluster-bootstrap interval |
| `<hazard>_validation/conformance.csv` | required physical orderings, pass/fail |
| `tropical_cyclone_validation/scores.json` | the same, as JSON |

All 22 of them total about 25 KB. They are small on purpose and they are
tracked on purpose.

**What happened when they were deleted.** A `filter-branch` stripped this whole
directory from the branch to remove heavy artefacts before publication. It also
took the evidence. Ten of seventeen hazards immediately read as
"T0 unvalidated" — which at the time was the *same value* as "scored against
its rival and lost", so the loss looked like a result rather than a gap. Salt
spray went from calibrated to unvalidated without a single number changing, and
the ladder printed `T0=12 T1=5` as though it were a finding.

The subtler half: `resolution.csv` holds the uncertainty, so losing it
*promoted* a hazard. Wind reads `T0 UNRESOLVED — the paired 95% interval spans
zero`; without the file it read `T2 CORRELATED` on a +0.0013 margin. **A missing
uncertainty file makes a model look better than it is.**

Absence is now `Tier.TX_NO_EVIDENCE`, ordered *below* the ladder, with
`Tier.is_rung` false — so a gap can no longer be mistaken for a verdict. That
makes the failure loud; it does not make the files disposable.

Regenerating them is not cheap: each comes from a harness in `examples/` that
reads gridMET, USGS, Storm Events, NADP or ASOS over the network.

## 2. Everything else — generated output, ignored, delete freely

Dashboards, gold parquet, cached rasters, source caches, sample frames. These
are build products; `.gitignore` already excludes them, which is why
`git add examples/demo_outputs/` stages only the 22 evidence files.

## If you need to strip this directory again

Keep the four filename patterns in the table above — `scores.csv`,
`resolution.csv`, `conformance.csv`, `scores.json`. Everything else can go. And
run `pytest tests/unit/validation/test_tiers.py` afterwards:
`test_every_declared_evidence_file_exists` asserts every hazard is *on* the
ladder and names any that are not.
