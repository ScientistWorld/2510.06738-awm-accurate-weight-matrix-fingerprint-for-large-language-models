# Verification Report

## Initial Assessment
The workspace started at `core_claim_plus` with a completed GPU run for the AWM reproduction. The claimed milestone was justified: the method implementation contains the paper's training-free weight-fingerprint computation, and the recorded scaled panel separates two related model pairs from five unrelated pairs with perfect ROC metrics.

## Issues Found
- **Minor**: Some fetched model metadata and tokenizer files were tracked directly under `data/` even though the runnable code uses `data/downloads/`. This made the repository noisier and partly duplicated public download artifacts.
- **Minor**: `scoring/DIRECTION.md` included architecture-specific wording that was more detailed than needed for a high-level method-safe direction file.
- **Minor**: `avg_z_score` in `scoring/reference.json` had a coefficient that was too high for this scaled benchmark. The reproduced Z-score is much larger than the paper's because the negative panel is small, so this metric should not dominate future gym scoring.
- **Minor**: The top-level evaluator imported NumPy and scikit-learn, so `scripts/evaluate.sh` was not standalone in the base login-node Python environment even though the scoring logic itself is lightweight.

## Fixes Applied
- Moved local fetched model directories fully under ignored `data/downloads/` and removed their tracked metadata/tokenizer files from git.
- Reworded `scoring/DIRECTION.md` to describe saved-parameter lineage verification without architecture-specific hints.
- Reduced the `avg_z_score` coefficient from `0.01` to `0.001`, preserving it as a secondary separation signal while limiting small-sample instability.
- Replaced the evaluator's NumPy/scikit-learn ROC and summary-statistics calls with pure-Python implementations, making `scripts/evaluate.sh` runnable without extra packages.
- Verified all Hugging Face model sources named in `scripts/download.sh` resolve with HTTP 200.
- Re-ran `scripts/evaluate.sh`, train/test evaluation scripts, Python compilation checks, and `python3 validate.py --compare`; all checks pass.

## Final Judgment
The workspace is ready to serve as a research gym for the reproduced core claim. Improve-mode agents can inspect the implemented method and results; from-scratch agents can use the method-agnostic problem/evaluation files, reusable `eval/` scripts, and scoring targets without importing the paper method.

The main limitation is scale: the benchmark uses a 2-positive / 5-negative public-model panel rather than the paper's 60-positive / 90-negative 7B/13B benchmark. This is documented and is consistent with `core_claim_plus`, not a full reproduction.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: scaled public-model panel rather than the full paper benchmark
