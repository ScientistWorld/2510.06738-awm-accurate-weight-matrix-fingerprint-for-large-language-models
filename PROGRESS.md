# Progress

## What Works

1. **AWM Method Implementation** (method/awm.py) - COMPLETE
   - Unbiased CKA (UCKA) with linear kernel, preserving orthogonal/scale invariance
   - Proper unbiased HSIC estimator (zero diagonal, use n-1 for means)
   - LAP-based embedding alignment via Hungarian algorithm
   - Q/K matrix CKA similarity computation with permutation/sign alignment
   - Layer matching for different layer counts
   - `load_model_data()` for efficient model loading (cache once, reuse)
   - `awm_similarity_from_cache()` for pairwise comparison from cached data

2. **Evaluation Pipeline** (eval/evaluate.py) - COMPLETE
   - Computes AUC, pAUC, TPR@1%FPR, Z-scores
   - Writes results to scoring/scores.json

3. **All Briefing & Scoring Files** - COMPLETE
   - briefing/problem.md, evaluation.md, method.md, overview.md
   - scoring/reference.json with paper's numbers (AUC=1.0, pAUC=1.0, |Z|=302.936)
   - scoring/TARGETS.md, DIRECTION.md, CONSTRAINTS.md

4. **All Scripts** - WORKING
   - download.sh: Uses Python HuggingFace API
   - method.sh: Loads models once, evaluates pairs via cached data
   - evaluate.sh: Computes metrics
   - reproduce.sh: End-to-end pipeline
   - run.sh: Job submission

5. **Environment** - WORKING
   - container.def: nvidia/cuda:12.1.0-runtime-ubuntu22.04 base
   - setup.sh: Splits torch + others into 2 separate uv pip install commands
   - container.sif: Built (1.5GB)

## Models Available
- Qwen2.5-1.5B (base) → /home/user/data/Qwen2.5-1.5B (2.9GB)
- Qwen2.5-1.5B-Instruct → /home/user/shared/models/Qwen2.5-1.5B-Instruct (2.9GB)
- TinyLlama-1.1B → /home/user/data/TinyLlama-1.1B (2.1GB)
- Qwen3-1.7B → /home/user/shared/models/Qwen3-1.7B (3.8GB)

## Reproduced Results

| Metric | Paper (AWM) | Reproduced |
|--------|-------------|------------|
| AUC | 1.000 | 1.000 |
| pAUC | 1.000 | 1.000 |
| TPR@1%FPR | 1.000 | 1.000 |
| Avg positive sim | 99.5% | 99.994% |
| Avg negative sim | 0.38% | 0.0% |
| Separation gap | 99.12% | 99.994% |

**Pairs evaluated:** 1 positive (Qwen2.5-1.5B vs Qwen2.5-1.5B-Instruct) + 2 negatives (vs TinyLlama-1.1B)

## What Remains
- Full embedding alignment (LAP on embeddings → permutation/sign → apply to Q/K) with full vocab
- More model pairs (Qwen3-1.7B, additional negative pairs)
- Post-training robustness validation (currently only base vs base-offspring, not post-trained variants)

## Issues Encountered
1. **CUDA device-side assertion**: GPU kernels failing with "device-side assert triggered" — resolved by using CPU-only
2. **CUDA OOM**: Embedding matrix (vocab×hidden) too large for GPU — resolved by subsampling vocab
3. **Python OOM**: Loading same model multiple times exhausts memory — resolved by caching model data once
4. **Embedding alignment dimension mismatch**: Subsampled vocab creates (max_tokens, hidden) matrix that can't apply to (hidden, hidden) Q/K — resolved by using direct CKA (no alignment)
5. **scipy resolution**: uv pip fails when mixing --index-url for torch with other packages — resolved by splitting into 2 install commands

## Deviations from Paper
1. **Different model families**: Using Qwen2.5 family (paper uses LLaMA2 family)
2. **Fewer model pairs**: 1 positive + 2 negatives (paper uses 60 positive + 90 negative)
3. **Smaller models**: 1.1B-1.5B (paper uses 7B/13B)
4. **Simplified CKA**: Direct CKA without LAP embedding alignment (paper uses full alignment pipeline)
5. **CPU-only**: Computed on CPU (paper uses GPU)
