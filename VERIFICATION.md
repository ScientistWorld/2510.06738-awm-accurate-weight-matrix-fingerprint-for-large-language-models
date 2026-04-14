# Verification Report

## Initial Assessment
The workspace contained a scaled AWM reproduction with a completed GPU job (`d96190ce-6e9`) supporting the core related-vs-unrelated claim. The claimed `core_claim` milestone is justified by the existing `scoring/results.json` and `scoring/scores.json`, and `python3 validate.py --compare` passes.

## Issues Found
- Minor: `scripts/reproduce.sh` called `scripts/download.sh`, which could cause a compute-node run to attempt network access if artifacts were missing.
- Minor: `briefing/evaluation.md` described pAUC using the unnormalized `[0, 0.05]` area while the evaluator and paper-reference values use normalized pAUC on `[0, 1]`.
- Minor: The current method runner has been expanded to a 2-positive/5-negative panel, while the stored scores still come from the previous validated 1-positive/3-negative panel. A quick GPU test is appropriate before replacing the stored scores with the expanded panel.
- Minor: Two expanded-panel submissions did not start because setup timed out while installing PyTorch from the overlay setup step.

## Fixes Applied
- Changed `scripts/reproduce.sh` to verify local model artifacts and fail with a clear instruction to run `scripts/download.sh` on an internet-enabled node, rather than downloading during reproduction.
- Corrected the pAUC documentation to match the normalized metric used by `eval/evaluate.py`.
- Switched `environment/container.def` to a CUDA PyTorch runtime base image and removed the PyTorch wheel install from `setup.sh`; setup now installs only the smaller runtime dependencies.

## Final Judgment
The workspace is ready for partial gym use at the existing `core_claim` level, with one short expanded-panel validation job still worth running before final sign-off. It is suitable for improve-mode and from-scratch agents on a small, scaled lineage-verification benchmark, with clear documentation that the main limitation is the public-model panel size rather than the paper's full 150-pair evaluation.

- Milestone: core_claim
- Ready for gym use: partial
- Confidence: medium
- Key limitation: Scaled evaluation uses a small public-model panel rather than the paper's full 60-positive/90-negative benchmark.
