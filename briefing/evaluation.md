# Evaluation: LLM Model Lineage Verification

## Metrics

All metrics are computed on a dataset of model pairs (positive = related, negative = unrelated):

### Primary Classification Metrics

1. **AUC (Area Under ROC Curve)**: Area under the receiver operating characteristic curve. Range [0, 1], higher is better. Perfect discrimination = 1.0.

2. **pAUC (Partial AUC)**: AUC restricted to FPR < 0.05 and normalized by the 0.05 FPR interval. Range [0, 1], higher is better. Measures discrimination at very low false positive rates.

3. **TPR@1%FPR (True Positive Rate at 1% False Positive Rate)**: The probability of correctly identifying a related pair when operating at a 1% false positive rate. Range [0, 1], higher is better.

### Similarity Score Metrics

4. **Similarity (%)**: The raw similarity score between a model pair. Range [0, 100], where 100 is maximum similarity. Related pairs should score high (~99-100%), independent pairs should score near zero.

5. **|Z| (Absolute Z-Score)**: How many standard deviations a positive pair's similarity is above the mean of negative pairs. Higher is better (more separable).

6. **Weight-Manipulation Detection Rate**: Fraction of controlled manipulated-weight pairs still detected as related to the original checkpoint. Higher is better.

## Reference Targets

Based on the paper's reported results:

| Method | AUC | pAUC | TPR@1%FPR |
|--------|-----|------|-----------|
| Prior method 1 | 0.957 | 0.906 | 0.867 |
| Prior method 2 | 0.778 | 0.362 | 0.300 |
| Paper method | **1.000** | **1.000** | **1.000** |

For the average |Z| score across all 60 positive pairs:
- Prior method 1: 28.142
- Prior method 2: 1.285
- Paper method: 302.936

Independent model pair similarity scores:
- Paper method: mean 0.49% (7B models), 0.26% (13B models)
- Prior method 2: mean 42.47% (7B), 47.44% (13B)
- Prior method 1: mean 3.56% (7B), 2.17% (13B)

Explicit weight-manipulation robustness:
- Paper method: 100% detection rate for permutation, signature flip, constant scaling, and orthogonal transformation across five tested base models

## Evaluation Protocol

1. **Pair Collection**: Curate a dataset of model pairs:
   - Positive pairs: base model and its derived offspring (SFT, CPT, RL, pruning, upcycling, multimodal)
   - Negative pairs: independent models with no shared ancestry

2. **Model Access**: Load the model artifacts required by the method under evaluation.

3. **Similarity Computation**: Compute a similarity score for each model pair using the fingerprinting method under evaluation.

4. **Classification**: Use the similarity scores to classify pairs as related or unrelated. Vary the threshold and compute ROC curve.

5. **Metric Computation**:
   - For AUC/pAUC: use all positive and negative pairs
   - For Z-score: compute mean and std of negative pair similarities, then compute Z = (positive_sim - neg_mean) / neg_std
   - Average Z-score across all positive pairs
   - For manipulation robustness: count manipulated-weight positives whose similarity exceeds the detection threshold

## Experiments

The paper evaluates on 6 post-training categories (10 pairs each = 60 positive pairs):
- SFT: Vicuna, Selfrag, WizardMath, Finance, 32K, Guanaco, etc.
- Continual Pretraining: CodeLlama, Llemma, Math, Coder variants
- RL: DPO, GRPO, RLHF variants
- Pruning: Minitron, Sheared-LLaMA variants
- Upcycling: MoE models (LLaMA-MoE, MiniCPM-MoE)
- Multi-modal: LLaVA, Qwen-VL, Qwen-Audio variants

Plus 90 negative (independent) pairs.

For a scientist reproducing this: use any available open-source LLM models. The minimum viable experiment is 2 positive pairs (same family, e.g., Llama2-7B base and Llama2-7B-chat) and 2 negative pairs (different families, e.g., Llama2-7B vs Qwen).
