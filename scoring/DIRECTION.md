# Research Direction

## Research Problem
This paper improves methods for verifying whether an LLM is derived from a base model (lineage verification). The core question is: can we reliably detect that a suspect model shares ancestry with a known base model, even after extensive post-training modifications that drastically alter weights and outputs?

## Core Contribution
The paper's novelty is a weight-matrix fingerprinting approach that:
1. Uses LAP (Linear Assignment Problem) on word embeddings to recover permutation/sign transformations
2. Uses Unbiased CKA (Centered Kernel Alignment) on Q and K projection matrices, which is invariant to orthogonal transformations and scaling

The scientist must work on improving the SAME KIND of contribution: extracting stable structural fingerprints from LLM weight matrices that survive post-training modifications.

## Approach Scope
The scientist should focus on the similarity computation between weight matrices. They may:
- Improve the embedding alignment step (LAP, different similarity metrics, token selection)
- Improve the weight comparison metric (different CKA variants, kernels, unbiased vs biased)
- Extend to additional weight matrices (V, O projections, FFN layers)
- Handle additional model architectures (non-decoder-only, non-RoPE)
- Improve robustness to specific post-training scenarios

The scientist may NOT:
- Use black-box methods (API queries, output distributions)
- Require training on the LLM being fingerprinted
- Use external datasets beyond model weights for comparison

## Out of Bounds
- Switching to black-box fingerprinting methods (API-based, output distribution analysis)
- Requiring additional training or fine-tuning on the LLM
- Using model outputs or activations (activation-based fingerprinting)
- Comparing model behavior on test inputs rather than weights
