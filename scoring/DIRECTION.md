# Research Direction

## Research Problem
This paper improves methods for verifying whether an LLM is derived from a base model (lineage verification). The core question is: can we reliably detect that a suspect model shares ancestry with a known base model, even after extensive post-training modifications that drastically alter weights and outputs?

## Core Contribution
The paper's contribution is a training-free, white-box fingerprinting approach that extracts stable evidence from saved LLM parameters. The scientist must work on improving the same kind of contribution: model-parameter lineage verification that survives post-training modifications.

## Approach Scope
The scientist should focus on training-free similarity or evidence extraction from saved model parameters. They may:
- Improve how corresponding parameter evidence is matched across models
- Improve the parameter-space similarity metric
- Extend the comparison to additional saved-parameter groups
- Handle additional model architectures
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
