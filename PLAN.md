# Plan: holiday build

Kevin and Sudarshan learn fine-tuning together by building Wagwan LM. Goal: arrive with setup and data ready, so the days together go to training, reading outputs and fixing them.

## Definition of done (end of holiday)

1. A LoRA fine-tune of a small open model that answers everyday questions in Jamaican Patois.
2. A fixed test set of 40 prompts that were never used in training.
3. A blind A/B result: base model told to "answer in Patois" vs the fine-tune. Plus a meaning check: does the Patois answer still say what the English answer said?
4. A short write-up (one page): what we did, 5 good and 5 bad outputs, what to fix next.

Stretch only if time is left: a second training round on the corrections.

## Checking quality without a native speaker

Neither of us speaks Patois, so "sounds right" needs outside anchors:

- Real written Patois as reference: collect examples from existing sources (step 1 below) and compare outputs against them.
- An LLM judge with a fixed rubric: is it Patois or English with a few swapped words, is it a caricature, does it keep the meaning.
- If a native speaker can be found, have them check a sample of 20 to 50 outputs. Their verdict beats the judge.

## Open items (answer before meeting)

- Dates: which days are you both free, and for how many hours a day?
- Machines: does Sudarshan's machine have an NVIDIA GPU? If not, train on Kevin's laptop (RTX 4060, 8 GB). Backup: Kaggle notebooks (free GPU, weekly hour quota; check current limits, and verify the phone number on both accounts beforehand). If more is needed, rent a GPU by the hour elsewhere (Colab, RunPod, Vast.ai or similar).
- Which Patois? Written Patois has no single standard. Pick a register (informal chat) and a spelling convention (for example "mi", "yuh", "wah gwaan") from the reference sources. Write the rules in `data/style_guide.md`.
- Terms: check the terms of whichever large model writes the rewrites, and of the source dataset, before training on the output. Anthropic and OpenAI terms both have limits on using outputs to train other models; read them, or use an open-weight model for the rewrites. Decide before generating data.
- Budget: a hard cap for API cost for the data rewrite, set before starting.
- Native speaker: anyone who could check a sample?

## Choices (defaults, change if a reason shows up)

| Choice | Default | Why |
|---|---|---|
| Base model | Qwen2.5-1.5B-Instruct (fallback 0.5B if memory fails, 3B if it is easy) | fits 8 GB with QLoRA, instruct template already built in |
| Method | QLoRA with TRL `SFTTrainer`, LoRA rank 16 | the Hugging Face course chapter 11 recipe |
| Source of English Q&A | `databricks-dolly-15k` (human-written, open licence) | clean licence, short answers, varied topics |
| Data size | 1,500 to 3,000 pairs | enough to change style, small enough to spot-check |
| Data filter | LLM judge scores every pair 1 to 5, drop 1 to 2; read 100 by hand | catches the worst rewrites |
| Tracking | a CSV of every run: settings, loss, A/B result | keeps the story honest |

## Phase 1: before meeting (about 5 hours in total, keep it capped)

Only setup and data. Training and eval code get written together on site, since that is the part to learn.

| Step | Output | Time |
|---|---|---|
| 1. Find existing written Patois and Patois-English pairs; check licences | a list in `notes/sources.md` | 1 h |
| 2. Draft the style guide with 10 example sentences taken from those sources | `data/style_guide.md` v0 | 1 h |
| 3. Write the data script: reads Dolly, picks 3,000 short pairs, holds out 40 test prompts first, sends answers for rewrite, writes `train.jsonl` and `test_prompts.jsonl` | `src/make_data.py` | 2 h |
| 4. Run it on 20 pairs, read them, fix the rewrite prompt; then run the full batch | 3,000 pairs, local | 1 h |
| 5. Download model weights, datasets and packages so nothing needs a good connection; run a tiny example from the TRL docs to confirm the GPU setup works | offline-ready | 30 min |

## Phase 2: together

**Day 1: data and first run.**
1. Read 20 random pairs together against the reference sources. Write down what looks wrong.
2. Update the style guide and the rewrite prompt. Regenerate the weak part of the data.
3. Write `src/train.py`. First short training run (30 to 60 minutes).
4. Write 40 test prompts, 10 each: greetings and small talk, advice, explaining something, a short story or joke.

**Day 2: train and compare.**
1. Full training run. Save the adapter.
2. Write `src/eval.py`: runs the base model (with a Patois instruction) and the fine-tune on the 40 test prompts, writes a side-by-side sheet in random A/B order.
3. Blind A/B: pick the better one per prompt, with a one-line reason. Then run the LLM judge on the same sheet.
4. Group the failures into 3 to 5 types (too English, caricature, wrong words, lost the meaning).

**Day 3: fix and repeat.**
1. Change one thing aimed at the top failure type: more data of that kind, a different learning rate or rank.
2. Retrain, rerun the same 40 prompts, compare with day 2.
3. Meaning check: for 20 prompts, compare the English answer and the Patois answer and mark "same meaning, mostly, no".

**Day 4 (or last day): write-up.**
One page: the A/B table, the judge scores, the best and worst outputs, the next steps.

## Risks

| Risk | What to do |
|---|---|
| Rewritten Patois sounds like a caricature or like English with "mi" swapped in | real examples from the sources go into the rewrite prompt as few-shot; judge filter; hand-read |
| Neither of us can tell good Patois from bad | lean on reference sources and the judge; get a native speaker's check if at all possible |
| The model forgets how to answer properly | keep 10 to 20 percent of the data as plain English pairs; check the meaning on the test set |
| 8 GB runs out of memory | batch size 1 with gradient accumulation, shorter max length (512), or the 0.5B model; else move the run to Kaggle or a rented GPU |
| Not enough hours | cut stretch goals first, never cut the blind test |
| Dataset or model terms block sharing | keep everything private; do not publish the model or the data until the terms are checked |

## Not yet decided

- Whether to publish the adapter (needs terms check).
