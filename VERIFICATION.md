# Verification Report

## Initial Assessment
The workspace contained a scaled AWM reproduction with a completed GPU job (`d96190ce-6e9`) supporting the core related-vs-unrelated claim. The active milestone had been temporarily downgraded to `method_runs` after an absolute-UCKA aggregation patch, and `action.yaml` was still set to submit, but the stored per-layer results were sufficient to regenerate scores without another compute run.

## Issues Found
- Minor: Method-agnostic files leaked paper-specific implementation details (`briefing/evaluation.md` named selected matrices and method names; `scoring/EXPERIMENTS.md` named weight-matrix scores; constraints/direction mentioned specific components).
- Minor: `scoring/results.json` and `scoring/scores.json` still reflected the pre-patch signed aggregate for one negative pair, though stored per-layer Q/K values were available.
- Minor: `MILESTONES.md` and `action.yaml` were still at `method_runs`/`submit` after the patch.

## Fixes Applied
- Removed paper-specific algorithm and matrix names from method-agnostic and method-safe guidance files.
- Recomputed `scoring/results.json` and `scoring/scores.json` from recorded per-layer values using absolute Q/K aggregation; the core classification metrics remain perfect on the scaled panel.
- Restored the current milestone to `core_claim`, wrote final verification notes, and set `action.yaml` to `done`.

## Final Judgment
The workspace is ready for partial gym use. It is suitable for improve-mode and from-scratch agents on a small, scaled lineage-verification benchmark, with clear documentation that the main limitation is the 1-positive/3-negative public-model panel rather than the paper's full 150-pair evaluation.

- Milestone: core_claim
- Ready for gym use: partial
- Confidence: medium
- Key limitation: Scaled evaluation uses 1 positive and 3 negative model pairs rather than the paper's full 60-positive/90-negative benchmark.
