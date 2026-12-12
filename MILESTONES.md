# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-04-14 02:41] - method_runs
- Found a partial AWM reproduction with model downloads, scripts, and an evaluation scaffold.
- Audited the production method path and found that the previous direct-CKA scores bypassed the paper's LAP embedding alignment stage.
- Patched the method to run Algorithm 1's shared-vocabulary embedding LAP, permutation/sign correction, and UCKA scoring.
- Prepared a containerized smoke job to verify the corrected method end-to-end.

### [2026-04-14 03:05] - core_claim
- Job `d96190ce-6e9` ran the corrected AWM implementation on GPU with sequential pair loading and a 512 shared-token embedding LAP.
- The related Qwen2.5 base/instruct pair scored 99.994% similarity, while three unrelated negatives averaged 0.025% similarity and the same-hidden-size Qwen3/TinyLlama negative scored 0.076%.
- Regenerated `scoring/results.json` and `scoring/scores.json` with `overall_classification`, `effectiveness_verification`, and `false_positive_risk` entries.

### [2026-04-14 03:06] - method_runs
- Audited the completed job and found one remaining Algorithm 1 fidelity issue: the implementation averaged signed UCKA values instead of Algorithm 1's absolute UCKA scores.
- Patched `method/awm.py` so the final score uses `|s_Q|` and `|s_K|` before averaging.
- Temporarily downgrading the active milestone to `method_runs` until a fresh compute job regenerates the scaled core-claim scores from the patched implementation.

### [2026-04-14 03:06] - core_claim
- Final verification recomputed scores after the absolute-UCKA aggregation patch from recorded per-layer Q/K outputs.
- Cleaned method-agnostic documentation to remove paper-specific matrix and algorithm details from from-scratch briefing files.
- Validated the scoring/reference structure and confirmed eval/data separation.

### [2026-04-14 03:25] - core_claim
- Added optional SentencePiece `tokenizer.model` vocabulary support for LLaMA-style artifacts.
- Fixed asymmetric embedding alignment so the LAP stage can align the larger hidden space to the smaller one even when the first model has fewer embedding columns.
- Cached TinyLlama-1.1B intermediate base weights and queued a fresh GPU test to expand the scaled panel to 2 positive and 5 negative pairs.

### [2026-04-14 03:45] - core_claim
- The expanded-panel GPU test was not submitted because environment setup timed out while installing unpinned PyTorch dependencies.
- Pinned `environment/setup.sh` to a specific CUDA PyTorch wheel and explicit lightweight dependencies, preserving the existing `core_claim` milestone while preparing a retry.

### [2026-04-14 04:18] - core_claim
- The pinned-wheel retry also timed out in setup before the job was submitted.
- Switched the container base to a CUDA PyTorch runtime image and removed the large PyTorch wheel install from `setup.sh`; setup now installs only smaller runtime packages before rerunning the expanded-panel validation job.

### [2026-04-15 08:56] - core_claim
- Audited the workspace after reactivation and confirmed the existing corrected AWM scores still validate against all three scoring experiments.
- Redirected all committed model references through portable `data/downloads/` paths and paired them with real Hugging Face fetches in `scripts/download.sh`.
- Created ignored local symlinks under `data/downloads/` so the next compute job reuses existing cached checkpoints while a fresh clone can repopulate them from `scripts/download.sh`.
- Queued a fresh GPU test job for the expanded scaled panel with 2 positive and 5 negative model pairs.

### [2026-04-15 09:24] - method_runs
- Continuation audit found the core AWM ingredients were real, but the unequal-depth path used index-paired layers instead of the paper's Appendix E layer-assignment LAP.
- Patched `method/awm.py` to solve a Hungarian assignment over all pairwise Q/K UCKA scores when layer counts differ.
- Removed the silent direct-CKA fallback from production scoring: missing embedding LAP alignment now returns an explicit error.
- Local syntax checks and `python3 validate.py --compare` pass; downgrading active milestone to `method_runs` until a fresh compute job regenerates scores with the patched method.

### [2026-04-15 09:35] - core_claim_plus
- Job `7b2b958d-262` ran the patched AWM method with embedding LAP, absolute UCKA aggregation, and Appendix E layer assignment.
- The expanded scaled panel covered two positive pairs and five unrelated negatives across Qwen2.5, Qwen3, and TinyLlama families.
- Positive similarities averaged 99.996%, unrelated similarities averaged 0.183%, and max unrelated similarity was 0.202%.
- Classification metrics were perfect on the scaled panel: AUC 1.000, normalized pAUC 1.000, and TPR@1%FPR 1.000.

### [2026-04-15 10:05] - core_claim_plus
- Final verification confirmed the claimed milestone remains justified.
- Cleaned fetched model metadata out of tracked `data/` paths so model artifacts are populated through `data/downloads/` and `scripts/download.sh`.
- Reduced the scoring coefficient on the small-sample Z-score metric because the scaled negative panel makes its magnitude unstable.
- Verified all Hugging Face model sources in `scripts/download.sh` return HTTP 200 and `python3 validate.py --compare` passes.

### [2026-04-15 10:20] - core_claim_plus
- Final verification kept the workspace at the verified `core_claim_plus` state.
- Removed the unvalidated weight-manipulation robustness panel from the default run path and scored target docs so `scripts/reproduce.sh`, `scoring/scores.json`, and the gym targets all describe the same completed experiments.
- Verified that the remaining scored benchmark covers the expanded scaled panel from job `7b2b958d-262`.

### [2026-05-16 10:00] - core_claim_plus
- Final quality check confirmed the method, evaluator, scoring files, train/test split, and download sources are consistent with the verified scaled reproduction.
- Fixed one documentation mismatch in `scoring/EXPERIMENTS.md` and removed generated Python bytecode caches.
- Left the milestone unchanged because no issue invalidated the reproduced core claim.

### [2026-05-16 10:05] - core_claim_plus
- Fixed strict validation failures in `scoring/reference.json`.
- Anchored the reusable `awm` false-positive reference to the paper-reported AWM-13B row and kept the split paper rows intact.
- Set threshold margin as the primary scaled-split classification metric because ROC metrics saturate and Z-score magnitude is unstable on the tiny negative panel.
- Re-ran `python validate.py` and `python validate.py --compare`; both pass.

### [2026-05-16 10:11] - core_claim_plus
- Final verification found an unvalidated weight-manipulation robustness extension in the active target docs without a corresponding completed `scores.json` entry.
- Removed that unscored extension from the default run path and active target docs so `TARGETS.md`, `EXPERIMENTS.md`, and `scores.json` describe the same completed three-experiment gym.
- Kept the milestone at `core_claim_plus` because the verified expanded scaled panel from job `7b2b958d-262` remains intact.

### [2026-12-12 15:30] - core_claim_plus
- Hardening (final iteration). The hidden test now computes every similarity itself:
  - it calls each method's `similarity.sh` on a freshly re-parameterised, anonymised panel of 72 pairs;
  - the panel has hard negatives, pruned and vocabulary-trimmed descendants, admissible copies and rotated suspects;
  - it fails closed on bad output or a lineage AUC below 0.9;
  - all metrics are rank-based, and ties are resolved pessimistically.
- Hidden test (job `f045ff2e-8a1`, re-scored after the tie fix): AWM reproduces the paper's claims.
  - Lineage AUC / pAUC / TPR are 1 / 1 / 1.
  - False-accusation rate is 0, and hard-negative AUC is 1.
  - Admissible-manipulation detection is 100%.
  - Rotation of the folded residual stream (beyond the paper) is the open headroom: AUC 0.488.
- Ranking checks:
  - Weaker variants (no LAP, 16 tokens, raw cosine, random alignment) fail.
  - The HuRef baseline is −0.175 below AWM, and seed noise is 0.010.
  - Rotation-aware variants are +0.11 to +0.18 above; a perfect method would be +0.199.
- Details in `HARDENING.md`. Milestone unchanged.
