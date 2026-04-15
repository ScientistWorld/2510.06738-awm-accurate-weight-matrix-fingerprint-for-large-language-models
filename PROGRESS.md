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
   - Writes `scoring/scores.json` with entries matching `scoring/reference.json`.

3. **Scripts and environment** are ready for rerunning the scaled reproduction:
   - `scripts/run.sh` runs `scripts/method.sh` followed by `scripts/evaluate.sh`.
   - `scripts/method.sh` calls `scripts/run_awm.py`.
   - `scripts/run_awm.py` now loads each model pair sequentially, records model paths for honest baseline recomputation, and fails on pair errors rather than converting them to zero-similarity scores.
   - `environment/setup.sh` installs torch, numpy, scipy, scikit-learn, safetensors, huggingface_hub, and sentencepiece using `uv pip install --system`.

## Results Achieved

The corrected LAP-enhanced AWM run completed in job `d96190ce-6e9` on a CUDA test node. It evaluated one related Qwen2.5 base/instruct pair and three unrelated public-model pairs, including the same-hidden-size Qwen3-1.7B vs TinyLlama-1.1B negative.

After auditing that run, I found and patched one remaining Algorithm 1 fidelity issue: the final score was averaging signed UCKA scores instead of absolute UCKA scores. The stored per-layer Q/K values from job `d96190ce-6e9` were sufficient to recompute `scoring/results.json` and `scoring/scores.json` with the corrected absolute-value aggregation without rerunning the GPU job.

The continuation audit on 2026-04-15 found another fidelity issue in the unequal-depth path: it used index-paired layers instead of the paper's layer-assignment LAP. That code path is now patched, and the active milestone is temporarily lowered to `method_runs` until the expanded GPU job regenerates scores from the patched implementation.

Current validated status:

| Check | Status |
|-------|--------|
| Python syntax for method/eval/runner | Passed locally with `python3 -m py_compile` |
| Full dependency tests | Passed in job `d96190ce-6e9` |
| LAP-enhanced AWM pair run | Passed in job `d96190ce-6e9` |
| Fresh `scores.json` with all reference experiments | Passed after regenerating scores with absolute UCKA aggregation |
| Appendix E layer-assignment implementation | Patched locally; pending compute rerun |

Reproduced scaled results:

| Experiment | Metric | Paper AWM | Reproduced AWM |
|------------|--------|-----------|----------------|
| overall_classification | AUC | 1.000 | 1.000 |
| overall_classification | normalized pAUC | 1.000 | 1.000 |
| overall_classification | TPR@1%FPR | 1.000 | 1.000 |
| effectiveness_verification | positive similarity (%) | 99.5 | 99.994 |
| effectiveness_verification | negative similarity (%) | 0.38 | 0.042 |
| false_positive_risk | max negative similarity (%) | 1.5 | 0.125 |

## What Remains

- A new GPU test job is queued to rerun the scaled benchmark with the patched layer-assignment method and a second positive pair: TinyLlama-1.1B intermediate base vs TinyLlama-1.1B Chat. If it passes, the current smoke panel will expand from 1 positive / 3 negative pairs to 2 positive / 5 negative pairs and restore `core_claim`.
- Higher milestones would require expanding toward the paper's full 60 positive / 90 negative pair benchmark.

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
13. The continuation audit found the unequal-depth path was pairing layers by index instead of solving the paper's layer assignment. This has been fixed, but regenerated scores from the patched path are pending the submitted GPU job.

## Deviations from Paper

1. **Model scale and families**: Current smoke evaluation uses 1.1B-1.7B public models instead of the paper's 7B/13B LLaMA2-centered benchmark.
2. **Pair count**: Current completed smoke evaluation covers 1 positive and 3 negative pairs rather than 60 positive and 90 negative pairs. The queued job expands this to 2 positive and 5 negative pairs.
3. **Shared-token cap**: The LAP step is configurable via `AWM_MAX_SHARED_TOKENS`; the scaled smoke job used 512 shared tokens for memory/runtime. The paper's Appendix C.1 reports AWM remains effective with as few as 100 shared tokens, so this preserves the algorithm while scaling compute down.
