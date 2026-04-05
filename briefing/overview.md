# Overview: AWM — Accurate Weight-Matrix Fingerprint for LLMs

- **Paper ID:** 2510.06738
- **Title:** AWM: Accurate Weight-Matrix Fingerprint for Large Language Models
- **Domain:** Machine Learning / LLM Intellectual Property Protection
- **TL;DR:** A training-free method using weight matrix similarity (LAP + UCKA) to determine if an LLM was derived from a base model, robust to all post-training modifications.

## Short Summary

This paper addresses the problem of verifying whether a suspect LLM was trained from scratch or derived from an existing base model. The authors propose AWM (Accurate Weight-Matrix Fingerprint), which uses the Linear Assignment Problem (LAP) to extract permutation/sign transformations from word embeddings, then applies Unbiased Centered Kernel Alignment (UCKA) on Q and K projection matrices to compute a robust similarity score. The method is training-free, computationally efficient (~30s on GPU), and achieves perfect AUC (1.0) on 150 model pairs while maintaining near-zero false positive rates.

## Key Results

- **AWM achieves AUC = 1.000** on 150 model pairs (60 positive + 90 negative), vs 0.957 for HuRef and 0.778 for REEF
- **Near-zero false positive rate**: mean similarity 0.49% on independent 7B model pairs, compared to 42.47% for REEF
- **Robust to all 6 post-training categories**: SFT, continued pretraining (up to 5.5T tokens), RLHF/DPO, pruning, upcycling, and multimodal adaptation
- **Fast computation**: ~30 seconds on a single NVIDIA 3090 GPU for comparing two 7B models
