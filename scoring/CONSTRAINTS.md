# Scientist Constraints

## Model Access
The scientist must use **white-box access**: the method requires access to model weight files (safetensors or pytorch_model.bin). No API access, no inference-only evaluation. The method must operate on static weight matrices, not dynamic activations.

## Data
The scientist must use the same evaluation setup:
- **Positive pairs**: Models that share ancestry (e.g., base model → fine-tuned model)
- **Negative pairs**: Independent models with no shared training
- Any open-source LLM models available on HuggingFace are acceptable for evaluation
- The scientist should NOT train any models — only analyze existing weights

## Method
The scientist must implement a **weight-based, training-free** fingerprinting method:
- Must NOT fine-tune, prompt, or modify the LLM being analyzed
- Must compute similarity from weight matrices (Q, K, embeddings, etc.)
- May NOT use output-based or activation-based comparisons

## Compliance Checklist
- [ ] Method operates on model weight files (white-box), not API calls or outputs
- [ ] No training or fine-tuning performed on the LLM being analyzed
- [ ] Evaluation uses model pair classification (related vs unrelated)
- [ ] Metrics include AUC, pAUC, TPR@1%FPR, and |Z| score
