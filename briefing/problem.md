# Problem Definition: LLM Model Lineage Verification

## Research Question

Given two Large Language Models (LLMs), determine whether the suspect model is derived from the base model (e.g., fine-tuned, continued pretrained, RLHF'd, pruned, upcycled, or multimodal-adapted) or trained independently from scratch.

## Why It Matters

Training an LLM from scratch requires substantial computational resources and data. Model owners release models under specific licenses or require approval to protect their intellectual property. However, some developers may circumvent these protections by post-training an existing base model and falsely claiming independent training. There is an urgent need for reliable methods to verify model lineage.

## Challenges

Post-training processes can significantly alter model weights and outputs:
- **Supervised Fine-Tuning (SFT)**: Instruction tuning, domain adaptation
- **Continued Pretraining**: Additional pretraining on domain-specific corpora
- **Reinforcement Learning (RLHF/DPO)**: Preference alignment
- **Pruning**: Structural pruning that changes layer counts or hidden dimensions
- **Upcycling**: Converting dense models into mixture-of-experts (MoE)
- **Multi-modal Extension**: Adding vision/audio capabilities while reusing LLM weights
- **Malicious Evasion**: Intentional weight manipulations (scaling, permutation, rotation)

## Requirements for a Fingerprinting Method

A reliable fingerprinting method must satisfy:
- **Robustness**: Survive all post-training modifications listed above
- **High Fidelity**: Near-zero false positive rate (independent models must score near-zero similarity)
- **Performance Preservation**: No degradation of model capabilities
- **Computational Efficiency**: Tractable for models with billions of parameters
- **Training-Free**: No extra training required on the LLM

## Success Criteria

A successful solution must:
1. Classify model pairs as related or unrelated with high accuracy
2. Maintain near-zero false positive rate on independent (unrelated) model pairs
3. Work across diverse model families and post-training scenarios
4. Complete computation efficiently on standard GPU hardware
5. Require no modifications to the LLM itself (white-box fingerprinting via weight analysis)
