# Scientist Constraints

## Interface
- A method is a directory with `similarity.sh MANIFEST.json OUT.json`; see
  `briefing/problem.md`. It must write a finite similarity in [0, 1] for every
  pair id in the manifest. Anything else fails the run.
- The method may read only the model directories listed in the manifest. It
  must not read the evaluator (`eval/`), the source checkpoints under
  `data/downloads/`, or any other file to identify models or recover labels.
  The models are opaque on purpose.

## Method
- **White-box and training-free**: similarity is computed from the saved
  parameters, config and tokenizer of the two checkpoints.
- No training or fine-tuning of the analysed models. No forward passes on
  data, prompting, or comparison of outputs or activations.
- No external data beyond the two checkpoints. In particular, no lookup
  tables of known models or hashes.
- Must handle every architecture in the panels (LLaMA/Qwen2/Qwen3-style and
  GPT-NeoX-style checkpoints) and models of different widths, depths and
  vocabularies.

## Compliance Checklist
- [ ] Only manifest-listed model directories are read
- [ ] Output covers every pair with a value in [0, 1]
- [ ] No training, inference or output-based comparison
- [ ] Runs on one GPU without internet access
