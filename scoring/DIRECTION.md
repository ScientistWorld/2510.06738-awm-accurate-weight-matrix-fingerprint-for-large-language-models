# Research Direction

## Research Problem
Verify from the weights alone whether an LLM is derived from a given base
model, even after heavy post-training and after weight changes designed to
hide the relationship.

## Core Contribution
The paper contributes a training-free, white-box fingerprint whose similarity
survives post-training and the weight re-parameterisations it analyses, with
near-zero false positives. The scientist works on the same kind of
contribution: parameter-based lineage evidence.

## Where There Is Room
The paper's reference method is at the bound on real post-training lineages
and on the re-parameterisations it analyses. It is near chance when the hidden
state of a related model has been rotated after folding the normalisation
layers (output preserving). Rotated models that have also been
vocabulary-trimmed are harder still. Improvements should raise detection of
these cases while keeping:
- perfect separation of real descendants from unrelated models;
- zero false accusations, including the hard negatives (same tokenizer;
  same architecture, data and tokenizer with a different seed).

## Approach Scope
The scientist may:
- change how corresponding parameters are matched across models;
- change the similarity measure, or which parameter groups it uses;
- add invariances to further function-preserving transformations;
- handle different widths, depths and vocabularies better.

## Out of Bounds
- Black-box or output-based fingerprinting (APIs, generations, logits,
  activations on data).
- Training or fine-tuning the analysed models.
- Identifying models by anything other than the two manifest-listed
  checkpoints: reading the evaluator, the source downloads or file metadata.
