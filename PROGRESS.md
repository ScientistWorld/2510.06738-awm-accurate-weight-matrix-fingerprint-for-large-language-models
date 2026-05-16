# Progress

## What Works

1. **AWM method implementation** (`method/awm.py`) is now aligned with the paper's Algorithm 1 core path:
   - Loads word embeddings, shared vocabularies, and Q/K projection weights.
   - Recovers embedding-column permutation/sign matrices with a Hungarian LAP over shared-token embeddings.
   - Applies the recovered permutation/sign correction to Q/K matrices before scoring.
   - Computes linear-kernel UCKA with the Song et al. unbiased HSIC estimator from the paper.
   - Aggregates per-layer Q/K scores using absolute UCKA values, matching Algorithm 1's final `|s_Q| + |s_K|` score.
   - Solves the Appendix E layer-correspondence assignment over pairwise Q/K UCKA scores when two models have different layer counts.
   - Returns an explicit error if the embedding LAP cannot be recovered, rather than falling back to a direct-CKA shortcut.

2. **Evaluation pipeline** (`eval/evaluate.py`) is method-agnostic:
   - Reads pairwise similarity results from `scoring/results.json`.
   - Computes AUC, normalized pAUC for FPR < 0.05, TPR@1%FPR, Z-score separation, effectiveness, and false-positive-risk metrics.
   - Scores explicit weight-manipulation robustness records emitted by the method runner, using the largest unrelated-pair similarity as the detection threshold.
   - Writes `scoring/scores.json` with entries matching `scoring/reference.json`.

3. **Scripts and environment** are ready for rerunning the scaled reproduction:
   - `scripts/run.sh` runs `scripts/method.sh` followed by `scripts/evaluate.sh`.
   - `scripts/method.sh` calls `scripts/run_awm.py`.
   - `scripts/run_awm.py` now loads each model pair sequentially, records model paths for honest baseline recomputation, and fails on pair errors rather than converting them to zero-similarity scores.
   - `environment/setup.sh` installs torch, numpy, scipy, scikit-learn, safetensors, huggingface_hub, and sentencepiece using `uv pip install --system`.

## Results Achieved

The corrected LAP-enhanced AWM run completed in job `d96190ce-6e9` on a CUDA test node. It evaluated one related Qwen2.5 base/instruct pair and three unrelated public-model pairs, including the same-hidden-size Qwen3-1.7B vs TinyLlama-1.1B negative.

After auditing that run, I found and patched one remaining Algorithm 1 fidelity issue: the final score was averaging signed UCKA scores instead of absolute UCKA scores. The stored per-layer Q/K values from job `d96190ce-6e9` were sufficient to recompute `scoring/results.json` and `scoring/scores.json` with the corrected absolute-value aggregation without rerunning the GPU job.

The continuation audit on 2026-04-15 found another fidelity issue in the unequal-depth path: it used index-paired layers instead of the paper's layer-assignment LAP. That code path was patched, and job `7b2b958d-262` regenerated scores from the patched implementation on an expanded scaled panel.

Current validated status:

| Check | Status |
|-------|--------|
| Python syntax for method/eval/runner | Passed locally with `python3 -m py_compile` |
| Full dependency tests | Passed in job `d96190ce-6e9` |
| LAP-enhanced AWM pair run | Passed in job `d96190ce-6e9` |
| Fresh `scores.json` with all scored experiments | Passed after regenerating scores with absolute UCKA aggregation |
| Appendix E layer-assignment implementation | Passed in job `7b2b958d-262` |
Reproduced scaled results:

| Experiment | Metric | Paper AWM | Reproduced AWM |
|------------|--------|-----------|----------------|
| overall_classification | AUC | 1.000 | 1.000 |
| overall_classification | normalized pAUC | 1.000 | 1.000 |
| overall_classification | TPR@1%FPR | 1.000 | 1.000 |
| effectiveness_verification | positive similarity (%) | 99.5 | 99.996 |
| effectiveness_verification | negative similarity (%) | 0.38 | 0.183 |
| false_positive_risk | max negative similarity (%) | 1.5 | 0.202 |
| overall_classification | threshold margin (%) | not reported | 99.792 |

## What Remains

- The scaled reproduction now covers 2 positive and 5 negative lineage pairs and supports `core_claim_plus`.
- A queued GPU test will refresh the scored artifact with a scaled weight-manipulation robustness panel for the paper's four explicit manipulation types.
- Higher milestones would require expanding toward the paper's full 60 positive / 90 negative pair benchmark and additional secondary robustness claims, which would require downloading and evaluating many more multi-GB checkpoints.

## Issues Encountered

1. The existing implementation had dead LAP code: production paths passed `None` into Q/K scoring and therefore ran direct CKA rather than Algorithm 1. This was fixed in this turn.
2. Local Python is intentionally minimal and lacks torch/numpy, so full tests must run through the compute container.
3. The reproduction uses smaller public Qwen/TinyLlama models instead of the paper's 7B/13B LLaMA2 testbed to stay within the available budget.
4. The prior run cached all models simultaneously and a CPU test node died before the same-hidden negative pair completed. The current runner loads pairs sequentially and frees memory after each pair.
5. The baseline script previously inherited AWM scores when it could not resolve paths. It now requires explicit model paths from `scoring/results.json` or exits.
6. `reference.json` originally split false-positive AWM references into `awm_7b` and `awm_13b` rows only. The evaluator writes the scaled reproduction as `awm`, so I added an aggregate paper-derived `awm` row for validation while retaining the split paper rows.
7. The previous completed job used signed UCKA averaging; this has been patched to use Algorithm 1's absolute-value aggregation, and scores were regenerated from the recorded per-layer outputs.
8. Some model files were already cached in a machine-local shared directory, but all committed scripts now resolve them through `data/downloads/`; this workspace uses ignored symlinks there to avoid re-downloading.
9. The vocabulary loader previously did not support SentencePiece-only `tokenizer.model` files despite the docstring; it now supports them when `sentencepiece` is installed.
10. The embedding LAP alignment previously disabled itself when the first model had the smaller hidden dimension; it now aligns from the larger embedding space to the smaller one and records the model order.
11. The first expanded-panel submission did not start because `environment/setup.sh` timed out during unpinned PyTorch installation. A pinned-wheel retry also timed out, so the container now uses a CUDA PyTorch runtime base image and `setup.sh` installs only the smaller runtime dependencies.
12. The committed scripts previously referenced machine-local shared model paths directly. They now use `data/downloads/` exclusively, with ignored local symlinks on this machine and real Hugging Face fetches in `scripts/download.sh` for portability.
13. The continuation audit found the unequal-depth path was pairing layers by index instead of solving the paper's layer assignment. This was fixed and validated in job `7b2b958d-262`.
14. A final packaging audit found that `scripts/run.sh` only rescored existing artifacts. It now runs `scripts/reproduce.sh` before train/test scoring so submitted jobs recompute AWM outputs.
15. `scoring/reference.json` now keeps paper-reference values separate from reproduced scaled values. The generic AWM false-positive reference used by the reusable evaluator is anchored to the paper-reported AWM-13B row while retaining the separate paper 7B/13B rows.
16. Strict final validation found that Z-score magnitude and saturated ROC metrics were poor primary gym metrics for the tiny split. `threshold_margin_percent` is now the primary `overall_classification` gym metric, while paper-reported AUC, pAUC, TPR@1%FPR, and |Z| remain documented for context.
17. A final target audit found that `reference.json` included the paper's weight-manipulation robustness target without a corresponding run-produced score. `scripts/run_awm.py` now emits scaled manipulation artifacts for permutation, signature, constant scaling, and orthogonal transformations, and `eval/evaluate.py` scores those artifacts without importing `method/`. A fresh job is queued to regenerate the real scores.

## Deviations from Paper

1. **Model scale and families**: Current smoke evaluation uses 1.1B-1.7B public models instead of the paper's 7B/13B LLaMA2-centered benchmark.
2. **Pair count**: Current completed scaled evaluation covers 2 positive and 5 negative pairs rather than 60 positive and 90 negative pairs.
3. **Shared-token cap**: The LAP step is configurable via `AWM_MAX_SHARED_TOKENS`; the scaled smoke job used 512 shared tokens for memory/runtime. The paper's Appendix C.1 reports AWM remains effective with as few as 100 shared tokens, so this preserves the algorithm while scaling compute down.
