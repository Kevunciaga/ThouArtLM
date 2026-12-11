# Wagwan LM

A small open language model, fine-tuned to answer everyday questions in Jamaican Patois (Jamaican Creole).

Two people build it together. Kevin builds the pipeline (data, training, evaluation). A native speaker is the authority on the language: they write the style guide, check the data and judge the results. The model is only as good as that ear.

Status: planning. Build window is the 2026 holidays. See [PLAN.md](PLAN.md) for the day-by-day plan, the choices and the open questions.

## What it is

- Supervised fine-tune (LoRA / QLoRA) of a small instruct model (default: Qwen2.5-1.5B-Instruct), small enough for one 8 GB GPU.
- Training data: English question and answer pairs from an openly licensed dataset (default: `databricks-dolly-15k`), with the answers rewritten into Patois and then hand-checked.
- Text only. No speech.

## What it is not

- Not a translator. It answers in Patois; it does not promise a faithful translation of arbitrary text.
- Not a claim about the one "correct" written Patois. Written Patois has no single standard. The style guide records the choices made here and who made them.
- Not a caricature generator. The goal is the real language as the speaker uses it, and the speaker's judgement decides what counts.

## How it is judged

1. A fixed set of 40 prompts that never appear in training.
2. Blind A/B by the native speaker: the base model told to "answer in Patois" against the fine-tune, order shuffled.
3. Meaning check: does the Patois answer still say what the English answer said?

Human judgement comes first. Any automatic judge is added only afterwards, so it cannot influence the human result.

## Repository layout

```
PLAN.md      holiday build plan, choices, risks, open questions
src/         data script, training script, evaluation script (to be written)
notes/       sources and licence checks, run log, findings
data/        local only, never committed: datasets, style guide drafts, outputs
```

The planned scripts are `src/make_data.py`, `src/train.py` and `src/eval.py`.

## Setup

Not written yet. Target: Python 3.11+, PyTorch with CUDA, `transformers`, `peft`, `trl`, `bitsandbytes`, `datasets`. The exact versions are pinned here once the first training run works.

## Data and licences

- Source data and the model that writes the rewrites have their own terms. Both must be checked before any training run, and the result is recorded in `notes/sources.md`.
- Nothing in `data/` is committed. Weights, adapters and generated data stay private until the terms are checked and the native speaker agrees to publishing.
- Do not publish a person's name or voice in the write-up without asking them.

## Credits

Language guidance and judging: to be named with the speaker's permission.
