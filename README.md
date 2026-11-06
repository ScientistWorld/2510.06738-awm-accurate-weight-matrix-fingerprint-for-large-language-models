# AWM: Accurate Weight-Matrix Fingerprint for Large Language Models

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2510.06738"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2510.06738-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2510.06738](https://arxiv.org/abs/2510.06738) |
|:---|:---|
| **Domain** | Machine Learning / LLM Intellectual Property Protection |
| **TL;DR** | A training-free method using weight matrix similarity (LAP + UCKA) to determine if an LLM was derived from a base model, robust to all post-training modifications. |

## Summary

This paper addresses the problem of verifying whether a suspect LLM was trained from scratch or derived from an existing base model. The authors propose AWM (Accurate Weight-Matrix Fingerprint), which uses the Linear Assignment Problem (LAP) to extract permutation/sign transformations from word embeddings, then applies Unbiased Centered Kernel Alignment (UCKA) on Q and K projection matrices to compute a robust similarity score. The method is training-free, computationally efficient (~30s on GPU), and achieves perfect AUC (1.0) on 150 model pairs while maintaining near-zero false positive rates.

## Problem

Given two Large Language Models (LLMs), determine whether the suspect model is derived from the base model (e.g., fine-tuned, continued pretrained, RLHF'd, pruned, upcycled, or multimodal-adapted) or trained independently from scratch.

## The paper's method

AWM (Accurate Weight-Matrix Fingerprint) is a training-free fingerprinting method for LLM model lineage verification. It uses weight matrix analysis to determine whether a suspect model is derived from a base model, even after extensive post-training.

## Key results of the paper

- **AWM achieves AUC = 1.000** on 150 model pairs (60 positive + 90 negative), vs 0.957 for HuRef and 0.778 for REEF
- **Near-zero false positive rate**: mean similarity 0.49% on independent 7B model pairs, compared to 42.47% for REEF
- **Robust to all 6 post-training categories**: SFT, continued pretraining (up to 5.5T tokens), RLHF/DPO, pruning, upcycling, and multimodal adaptation
- **Fast computation**: ~30 seconds on a single NVIDIA 3090 GPU for comparing two 7B models

## Run it

```bash
pip install sciworld
sw research 2510.06738 --mode innovate --agent claude-code
sw evaluate 2510.06738
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

