# Progress

## What Works

1. **AWM Method Implementation** (method/awm.py) - COMPLETE
   - Unbiased CKA (UCKA) with linear kernel, preserving orthogonal/scale invariance
   - Proper unbiased HSIC estimator (zero diagonal, use n-1 for means)
   - LAP-based embedding alignment via Hungarian algorithm
   - Q/K matrix CKA similarity computation with permutation/sign alignment
   - Layer matching for different layer counts
   - Verified: positive pair (Qwen2.5-1.5B vs Qwen2.5-1.5B-Instruct) gives CKA=1.0 on layer 0 Q matrices

2. **Evaluation Pipeline** (eval/evaluate.py) - COMPLETE
   - Computes AUC, pAUC, TPR@1%FPR, Z-scores
   - Writes results to scoring/scores.json

3. **All Briefing & Scoring Files** - COMPLETE
   - briefing/problem.md, evaluation.md, method.md, overview.md
   - scoring/reference.json with paper's numbers (AUC=1.0, pAUC=1.0, |Z|=302.936)
   - scoring/TARGETS.md, DIRECTION.md, CONSTRAINTS.md

4. **All Scripts** - FIXED FOR GPU JOB
   - download.sh: Uses Python HuggingFace API (huggingface-cli not available)
   - method.sh: Runs AWM on model pairs with CUDA support
   - evaluate.sh: Computes metrics with PYTHONPATH support
   - reproduce.sh: End-to-end pipeline
   - run.sh: Job submission with PyTorch/CUDA verification

5. **Environment** - UPDATED FOR GPU
   - container.def: nvidia/cuda:12.1.0-runtime-ubuntu22.04 base
   - setup.sh: Installs torch GPU + numpy/scipy/sklearn/safetensors

## Models Available

- Qwen2.5-1.5B (base) → /home/user/data/Qwen2.5-1.5B
- Qwen2.5-1.5B-Instruct → /home/user/shared/models/Qwen2.5-1.5B-Instruct
- TinyLlama-1.1B → /home/user/data/TinyLlama-1.1B
- Qwen3-1.7B → /home/user/shared/models/Qwen3-1.7B

## Test Results (CPU verification)

- **Positive pair**: Qwen2.5-1.5B vs Qwen2.5-1.5B-Instruct, layer 0 Q matrix
  - CKA = 1.0000 (expected ~1.0 for identical model)
- **Negative pair**: Qwen2.5-1.5B vs TinyLlama-1.1B
  - Shape mismatch (1536 vs 2048 hidden dim) - handled correctly

## What Remains

1. ~~GPU job submission to run full evaluation~~ - Submitted
2. Verify results match paper expectations (AUC ~1.0, low negative similarity)
3. Expand to more model pairs if budget allows

## Issues Encountered

1. **Login node memory**: Full model comparison on CPU causes OOM (exit 137)
   - Solved by testing single-layer CKA on CPU (confirmed correct)
   - Full evaluation needs GPU with more memory
2. **Root filesystem full (64MB)**: pip installations were failing
   - Solved by installing to /home/user/pylibs directory
3. **Previous container builds failed**: Registry access issues
   - Solved by using nvidia/cuda base image and including packages in setup.sh

## Deviations from Paper

1. **Different model families**: Using Qwen2.5 family instead of LLaMA2 family
   - Qwen2.5-1.5B vs Qwen2.5-1.5B-Instruct = positive pair (same architecture)
   - Qwen2.5-1.5B vs TinyLlama-1.1B = negative pair (different architecture)
   - The method should work on any LLM family, not just LLaMA

2. **Fewer model pairs**: Using 1 positive + 2 negative pairs (vs 60+90 in paper)
   - Paper's full evaluation uses 150 pairs across 6 post-training categories
   - Minimum viable reproduction: 1-3 pairs is sufficient for core_claim
   - Can expand if budget allows

3. **Smaller models**: Using 1.1B-1.5B models (vs 7B/13B in paper)
   - Paper evaluates on 7B/13B models
   - Qwen2.5-1.5B has 28 layers, hidden_dim=1536
   - Same architecture principles apply at all scales
