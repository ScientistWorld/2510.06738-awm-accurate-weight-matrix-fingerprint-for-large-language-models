# Verification Report

## Initial Assessment
The workspace started at `core_claim_plus`. That milestone is justified: the method implementation is recognizable as the paper's training-free LLM lineage fingerprinting algorithm, and the checked-in results show the scaled public-model panel separating two related pairs from five unrelated pairs with very low unrelated-pair similarity.

The environment is a scaled reproduction rather than the full 60-positive / 90-negative 7B/13B benchmark. The scale-down is documented and preserves the paper's experiment type: white-box, training-free model-pair lineage verification from saved model artifacts.

## Issues Found
- **Minor**: `scoring/EXPERIMENTS.md` described threshold margin as the primary metric after `reference.json` had been corrected to use the paper-reported Z-score as the primary metric. This was documentation drift, not a scoring-code error.
- **Critical, fixed**: Strict validation rejected two primary metrics. The generic `awm` false-positive reference used a non-table aggregate that was more than 2x from the scaled reproduction, and `overall_classification` used saturated AUC as primary after Z-score magnitude was found unstable on the tiny negative panel.
- **Minor**: Python bytecode caches were present under `method/`, `eval/`, and `scripts/` from lightweight validation runs.
- **Cosmetic / infrastructure**: `README.md` and `manifest.json` are currently mounted as busy root-owned character devices in this live workspace. I attempted to remove, move, and restore them from `HEAD`, but the filesystem reports `Device or resource busy`. This appears to be an environment mount artifact; the committed repository still contains normal blob versions of those files.
- **Cosmetic**: Previously tracked `trajectory/turn_*.jsonl` files were stale execution traces, not reusable gym assets.

## Fixes Applied
- Updated `scoring/EXPERIMENTS.md` so the overall classification experiment describes both paper-reported separation metrics and the additional scaled-split threshold-margin metric without claiming the latter is primary.
- Updated `scoring/reference.json` so the reusable evaluator's generic `awm` false-positive key is anchored to the paper's reported AWM-13B row while preserving the separate 7B/13B paper rows.
- Set `threshold_margin_percent` as the `overall_classification` primary gym metric because AUC, pAUC, and TPR saturate on the scaled train/test split. The paper-reported Table 3 metrics remain in `reference.json` for context, with zero scoring coefficient on the saturated ROC metrics and a tiny coefficient on the unstable Z-score magnitude.
- Removed generated Python bytecode caches.
- Removed stale tracked `trajectory/turn_*.jsonl` execution traces from the repository.
- Verified all Hugging Face model sources used by `scripts/download.sh` resolve to HTTP 200 for `config.json`.
- Re-ran lightweight checks:
  - `python validate.py`
  - `python validate.py --compare`
  - `python3 validate.py --compare`
  - `bash -n` for the shell entrypoints
  - `python3 -m py_compile` for method, evaluation, train/test, and runner code
  - `bash scripts/evaluate.sh /home/user/scoring/results.json`
  - `bash scripts/evaluate_train.sh /home/user/scoring/results.json`
  - `bash scripts/evaluate_test.sh /home/user/scoring/results.json`

## Final Judgment
The workspace is ready to serve as a research gym. Improve-mode agents can use the implemented method and reproduced results; from-scratch agents can use the method-agnostic problem statement, scoring docs, data-download script, and reusable evaluator without importing from `method/`.

The main limitation is evaluation scale. The benchmark is useful for core-claim development and anti-false-positive pressure, but it is much smaller than the paper's full benchmark and the ROC metrics saturate. The scored threshold margin and false-positive metrics partially mitigate that saturation.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: scaled public-model panel rather than the full paper benchmark
