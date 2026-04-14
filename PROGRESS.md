# Progress

## What Works

1. **AWM method implementation** (`method/awm.py`) is now aligned with the paper's Algorithm 1:
   - Loads word embeddings, shared vocabularies, and Q/K projection weights.
   - Recovers embedding-column permutation/sign matrices with a Hungarian LAP over shared-token embeddings.
   - Applies the recovered permutation/sign correction to Q/K matrices before scoring.
   - Computes linear-kernel UCKA with the Song et al. unbiased HSIC estimator from the paper.

2. **Evaluation pipeline** (`eval/evaluate.py`) is method-agnostic:
   - Reads pairwise similarity results from `scoring/results.json`.
   - Computes AUC, normalized pAUC for FPR < 0.05, TPR@1%FPR, Z-score separation, effectiveness, and false-positive-risk metrics.
   - Writes `scoring/scores.json` with entries matching `scoring/reference.json`.

3. **Scripts and environment** are ready for a smoke job:
   - `scripts/run.sh` runs `scripts/method.sh` followed by `scripts/evaluate.sh`.
   - `scripts/method.sh` calls `scripts/run_awm.py`.
   - `scripts/run_awm.py` now loads each model pair sequentially, records model paths for honest baseline recomputation, and fails on pair errors rather than converting them to zero-similarity scores.
   - `environment/setup.sh` installs torch, numpy, scipy, scikit-learn, safetensors, and huggingface_hub using `uv pip install --system`.

## Results Achieved

The previous `scoring/scores.json` was generated before this turn, using a direct Q/K CKA path that bypassed LAP. I am treating those numbers as superseded and not using them to claim `core_claim`.

Current validated status before the next job:

| Check | Status |
|-------|--------|
| Python syntax for method/eval/runner | Passed locally with `python3 -m py_compile` |
| Full dependency tests | Pending compute job; login Python does not have torch/numpy installed |
| LAP-enhanced AWM pair run | Pending compute job with sequential model loading |
| Fresh `scores.json` with all reference experiments | Pending compute job |

## What Remains

- Run the containerized smoke job on the downloaded model set:
  - Positive: Qwen2.5-1.5B vs Qwen2.5-1.5B-Instruct.
  - Negatives: Qwen2.5-1.5B vs TinyLlama-1.1B, Qwen2.5-1.5B-Instruct vs TinyLlama-1.1B, Qwen3-1.7B vs TinyLlama-1.1B.
- Inspect the resulting `scoring/results.json` and `scoring/scores.json`.
- If the LAP-enhanced method separates the positive and negative pairs, update the milestone to `core_claim`.
- If the smoke job exposes performance or memory issues, reduce pair coverage only after preserving the LAP + UCKA algorithm and retaining at least one positive and one non-trivial negative comparison.

## Issues Encountered

1. The existing implementation had dead LAP code: production paths passed `None` into Q/K scoring and therefore ran direct CKA rather than Algorithm 1. This was fixed in this turn.
2. Local Python is intentionally minimal and lacks torch/numpy, so full tests must run through the compute container.
3. The reproduction uses smaller public Qwen/TinyLlama models instead of the paper's 7B/13B LLaMA2 testbed to stay within the available budget.
4. The prior run cached all models simultaneously and a CPU test node died before the same-hidden negative pair completed. The current runner loads pairs sequentially and frees memory after each pair.
5. The baseline script previously inherited AWM scores when it could not resolve paths. It now requires explicit model paths from `scoring/results.json` or exits.

## Deviations from Paper

1. **Model scale and families**: Current smoke evaluation uses 1.1B-1.7B public models instead of the paper's 7B/13B LLaMA2-centered benchmark.
2. **Pair count**: Current smoke evaluation covers 1 positive and 3 negative pairs rather than 60 positive and 90 negative pairs.
3. **Shared-token cap**: The LAP step is configurable via `AWM_MAX_SHARED_TOKENS`; the pending smoke job uses 512 shared tokens for memory/runtime. The paper's Appendix C.1 reports AWM remains effective with as few as 100 shared tokens, so this preserves the algorithm while scaling compute down.
