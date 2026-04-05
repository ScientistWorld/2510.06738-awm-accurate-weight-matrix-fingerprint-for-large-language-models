# Paper's Method: AWM — Accurate Weight-Matrix Fingerprint

## Key Contribution

AWM (Accurate Weight-Matrix Fingerprint) is a training-free fingerprinting method for LLM model lineage verification. It uses weight matrix analysis to determine whether a suspect model is derived from a base model, even after extensive post-training.

## Approach

The core insight is that weight manipulations allowed by post-training processes are constrained: Q and K projection matrices can only be modified via constant scaling, permutation/sign flips, and orthogonal transformations — all of which preserve certain similarity metrics.

### Algorithm Overview

The method works in two stages:

**Stage 1 — Extract permutation and signature from word embeddings:**
- Find overlapping vocabulary tokens between two models
- Build cosine similarity matrix between embedding columns
- Solve Linear Assignment Problem (LAP) via Hungarian algorithm to find optimal permutation
- Extract signs from matched pairs to build signature matrix

**Stage 2 — Compute UCKA similarity on Q and K matrices:**
- For each layer, apply the recovered permutation and sign corrections to the base model's Q, K matrices
- Compute Unbiased Centered Kernel Alignment (UCKA) between transformed Q (and K) matrices
- UCKA is invariant to orthogonal transformations and constant scaling, making it robust to RoPE-related manipulations
- Average across all layers

### Key Components

1. **Unbiased CKA (UCKA)**: An unbiased estimator of Centered Kernel Alignment using linear kernel. Preserves the property that CKA(X, Y) = CKA(XU, YV) for orthogonal U, V and constants. Values range from -1 to 1.

2. **LAP (Linear Assignment Problem)**: Solved via Hungarian algorithm to find the optimal column-wise permutation between embedding spaces of two models, invariant to scalar factors.

3. **Weight Selection**: Only Q and K projection matrices are used for the final similarity, since they are the most constrained by the architecture (attention mechanism must preserve outputs).

## Main Claims

1. **Perfect discrimination**: Achieves AUC = 1.0 on 150 model pairs (60 positive, 90 negative)
2. **Robustness**: Survives all post-training types (SFT, CPT, RL, pruning, upcycling, multimodal)
3. **Near-zero false positives**: Mean similarity 0.49% on independent 7B pairs, vs 42.47% for REEF
4. **Efficiency**: Entire computation completes in ~30s on NVIDIA 3090 GPU
5. **Training-free**: No model fine-tuning required, does not impair model performance

## Why It Works

Theoretical analysis shows that to preserve model outputs, weight manipulations on Q/K matrices are constrained to:
- Column permutation and sign flips (recovered via LAP on embeddings)
- Orthogonal transformations (handled by UCKA invariance)
- Constant scaling (also handled by UCKA invariance)

This means the structural relationship between Q/K matrices of related models is preserved even through aggressive post-training, and can be detected via the UCKA metric.
