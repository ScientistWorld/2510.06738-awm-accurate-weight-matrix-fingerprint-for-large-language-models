# Problem Definition: LLM Model Lineage Verification

## Research Question

Given white-box access to two large language model checkpoints, a *base* and a
*suspect*, decide whether the suspect was derived from the base (fine-tuned,
continued-pretrained, RL-tuned, pruned, ...) or trained independently from
scratch. A method outputs a similarity score in [0, 1] for every pair: higher
means "more likely derived".

## Why It Matters

Training an LLM from scratch is expensive, and model licences restrict how
released weights may be reused. A developer can post-train an existing model
and claim it was trained independently. Owners and third parties need a
reliable, cheap check of model lineage that works from the weights alone.

## What Makes It Hard

1. **Real post-training changes the weights.** Supervised fine-tuning, long
   continued pretraining (trillions of tokens), RL, pruning of hidden
   dimensions or whole blocks, and vocabulary changes all move the weights
   away from the base.
2. **The parameterisation is not unique.** Many different weight settings
   compute exactly the same function. Hidden units can be permuted, signs
   flipped, matrices rescaled and rotated, and normalisation weights folded
   into neighbouring layers, all without changing a single output. A derived
   model can therefore look completely different coordinate-wise, whether by
   accident or on purpose to evade detection.
3. **Unrelated models can look alike.** Models trained with the same
   architecture, tokenizer and data but different random seeds share a lot of
   statistical structure. So do models of different families that share a
   tokenizer. A method must not accuse these of being derived.

## Requirements for a Method

- **Training-free and white-box**: uses only the saved checkpoint files (config,
  tokenizer, weights). No training, no inference on data, no model outputs.
- **Robust**: related pairs must stay detectable under real post-training and
  under output-preserving re-parameterisations of the weights.
- **High fidelity**: near-zero false-accusation risk on unrelated pairs,
  including hard ones (same tokenizer; same architecture, data and tokenizer
  but a different seed).
- **Efficient**: tractable for billion-parameter models on one GPU.

## Interface Used by This Gym

A method is a directory with an executable `similarity.sh`:

```
bash <method_dir>/similarity.sh MANIFEST.json OUT.json
```

`MANIFEST.json` lists model directories (`{"models": {id: dir}, "pairs":
[{"pair_id", "model_a", "model_b"}]}`, with `model_a` the base and `model_b` the
suspect). Each model directory holds `config.json`, `tokenizer.json` and
`model.safetensors`. `OUT.json` must map every `pair_id` to a finite similarity
in [0, 1]. Model ids are opaque. Configs are sanitised and carry no
names or provenance.
