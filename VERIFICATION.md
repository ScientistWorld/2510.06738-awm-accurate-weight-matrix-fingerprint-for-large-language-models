# Verification Report

## Initial Assessment
The workspace started at `core_claim_plus`. That milestone remains justified: the implemented method follows the paper's training-free, white-box LLM lineage fingerprinting workflow, and the checked-in results show the scaled public-model panel separating two related model pairs from five unrelated pairs with very low unrelated-pair similarity.

This is a scaled reproduction, not the paper's full 60-positive / 90-negative 7B/13B benchmark. The scale-down is documented in `PROGRESS.md` and preserves the problem procedure: compare local saved model artifacts, produce pairwise lineage scores, and evaluate related-vs-unrelated discrimination plus false-positive risk.

## Issues Found
- **Critical, fixed**: The active target documentation listed `weight_manipulation_robustness`, but `scoring/scores.json`, `scores_train.json`, and `scores_test.json` did not contain that experiment. This would have created a phantom gym target.
- **Minor, fixed**: `scripts/download.sh` assumed `huggingface-cli` was preinstalled on the login node. It is not present in this workspace, so a fresh download could fail despite the URLs being valid.
- **Minor**: `scoring/reference.json` still contains the paper's manipulation-robustness table for context, but that experiment is not part of the active reproduced score set. This is acceptable because unreproduced reference experiments may remain in `reference.json`; it is not listed in `TARGETS.md` or `EXPERIMENTS.md`.
- **Cosmetic**: Generated Python bytecode caches appeared during verification and were removed.
- **Cosmetic**: Previously tracked `trajectory/turn_*.jsonl` execution traces were not reusable gym assets.

## Fixes Applied
- Removed the unvalidated manipulation-robustness extension from the default method runner, active evaluator output, `scoring/TARGETS.md`, and `scoring/EXPERIMENTS.md`.
- Updated `MILESTONES.md` and `PROGRESS.md` so they no longer claim a queued manipulation-robustness job is part of the completed gym.
- Added a `uv run --with huggingface_hub==0.24.7` fallback to `scripts/download.sh` when `huggingface-cli` is unavailable.
- Removed stale tracked `trajectory/turn_*.jsonl` traces from the repository.
- Verified all Hugging Face model pages referenced by `scripts/download.sh` return HTTP 200.
- Re-ran lightweight checks:
  - `bash -n` for all shell entrypoints
  - `python3 -m py_compile` for runner and evaluator code
  - `bash scripts/evaluate.sh /home/user/scoring/results.json`
  - `bash scripts/evaluate_train.sh /home/user/scoring/results.json`
  - `bash scripts/evaluate_test.sh /home/user/scoring/results.json`
  - `python3 validate.py --compare`

## Final Judgment
The workspace is ready to serve as a research gym. Improve-mode agents can use the implemented AWM reproduction and current scores; from-scratch agents can use the problem statement, data-download path, and evaluators without importing or depending on `method/`.

The key limitation is scale: the benchmark is a public 1.1B-1.7B model panel, not the full paper benchmark. The active scoring mitigates saturation with threshold-margin and false-positive metrics, but higher milestones would require more model pairs and additional robustness experiments.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: scaled public-model panel rather than the full paper benchmark
