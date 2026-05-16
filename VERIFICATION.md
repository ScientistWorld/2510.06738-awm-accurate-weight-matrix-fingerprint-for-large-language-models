# Verification Report

## Initial Assessment
The workspace started at `core_claim_plus`. That milestone is justified: the method code implements the paper's weight-based lineage fingerprint rather than a surrogate, and job `7b2b958d-262` produced a completed scaled panel with 2 related model pairs, 5 unrelated pairs, perfect ROC metrics, high related-pair similarity, and low unrelated-pair similarity.

The main benchmark is scaled down from the paper's full 60-positive / 90-negative 7B/13B setup to public 1.1B-1.7B checkpoints, but the computational procedure remains the paper's method and the deviation is documented.

## Issues Found
- **Minor**: An unvalidated weight-manipulation robustness experiment had been added to docs and the default run path, but the checked-in `scoring/scores.json` did not contain that experiment. This made `TARGETS.md`, `EXPERIMENTS.md`, `scripts/reproduce.sh`, and the actual gym score baseline disagree.
- **Minor**: Root-level tracked `jobs/` logs and `trajectory/` traces were execution artifacts, not reusable gym assets.
- **Minor**: `PROGRESS.md` still described a queued secondary job and "all reference experiments" even though the verified milestone only covers the three scored core-claim experiments.

## Fixes Applied
- Removed the unvalidated manipulation panel from the default `scripts/run.sh` and `scripts/reproduce.sh` flow.
- Removed the unvalidated manipulation target from `scoring/TARGETS.md`, `scoring/EXPERIMENTS.md`, `scoring/CONSTRAINTS.md`, and `briefing/evaluation.md` so method-agnostic scoring docs now match `scoring/scores.json`.
- Tightened `eval/evaluate.py` so the standard evaluator writes only the verified scored experiments.
- Removed the unused `scripts/run_manipulation.py` file.
- Removed tracked `jobs/` and `trajectory/` artifacts from the repository.
- Updated `CHECKLIST.md`, `PROGRESS.md`, and `MILESTONES.md` to describe the final verified `core_claim_plus` state.
- Verified all Hugging Face model pages referenced by `scripts/download.sh` return HTTP 200.
- Re-ran lightweight checks: `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, `python3 -m py_compile`, and `python3 validate.py --compare`; all passed.
- Updated `scripts/run.sh` so a submitted job recomputes the AWM method via `scripts/reproduce.sh` before producing train/test split scores.
- Cleaned `scoring/reference.json` so paper-reference entries no longer store reproduced scaled false-positive or threshold-margin values.

## Final Judgment
The workspace is ready to serve as a research gym for the reproduced core claim. Improve-mode agents can inspect the implemented AWM method and compare against the checked-in scores. From-scratch agents can use the method-agnostic problem statement, evaluation docs, data download script, and reusable `eval/` pipeline without importing or depending on `method/`.

The remaining limitation is scale: this is a public-model scaled benchmark rather than the paper's full benchmark. It is still useful because it includes more than one positive family, several unrelated negatives, a same-hidden-size negative case, low false-positive scores, and train/test slice evaluators.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: scaled public-model panel rather than the full paper benchmark
