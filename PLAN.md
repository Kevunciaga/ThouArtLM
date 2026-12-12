# Plan: Thou Art LM

Kevin and Sudarshan learn fine-tuning together: a small open model fine-tuned to answer in archaic English (Early Modern English, the English of Shakespeare and the King James Bible).

Changed 2026-12-12 from Jamaican Patois: written Patois is too scarce, and neither of us can judge it. Archaic English has lots of public-domain text, a teacher model can write it, and we can both read it. Patois stays parked as a harder second project (notes in `notes/sources.md`).

## Definition of done

1. A LoRA fine-tune that answers everyday questions in archaic English and still gives correct, useful answers.
2. A fixed test set of 40 prompts that were never used in training.
3. A blind A/B result: base model told to "answer in archaic English" vs the fine-tune. Plus a meaning check: does the archaic answer still say what a plain answer would say?
4. A short write-up: what we did, 5 good and 5 bad outputs, what to fix next.

## Target style

Early Modern English, around 1600. Write the rules in `notes/style_guide.md`.
- Pronouns: thou (subject), thee (object), thy/thine (possessive), ye (plural).
- Verb endings: "thou hast", "thou art", "thou knowest"; "he hath", "she doth", "it maketh".
- Words: 'tis, ere, hither, whither, wherefore (= why), prithee, methinks, nay, aye.
- Not a caricature: no "forsooth" in every line, no fake "-eth" on every word. Modern facts are fine, said in old style.

## Choices (defaults, change if a reason shows up)

| Choice | Default | Why |
|---|---|---|
| Student models | LiquidAI/LFM3-1.7B and Qwen/Qwen3.5-2B | both load and run on the 8 GB laptop |
| Teacher (writes the training answers) | Qwen/Qwen3.5-9B, 4-bit, local, prompted to answer in archaic English | Apache 2.0 allows training on its outputs. Claude cannot be the teacher: Anthropic's Usage Policy bans training models on Claude outputs |
| Second teacher (comparison) | self-distillation: each student, prompted, is its own teacher | Travis's method for caveman models; tests whether a bigger teacher is worth it |
| Method | LoRA with TRL `SFTTrainer`, then the learning track below | Hugging Face course chapter 11 recipe |
| Prompts | instructions from `databricks-dolly-15k` (only the questions; the teacher writes the answers) | human-written, open licence (confirm), varied |
| Data size | 1,500 to 3,000 prompts, each with a teacher answer | enough to change style, small enough to spot-check |
| Reference text | 2 to 3 short examples in the teacher prompt (few-shot), written from Shakespeare-style rules | enough to fix the style; no reference dataset needed |
| Tracking | `notes/log.md` plus a CSV of every run | keeps the story honest |

How the data is made (response distillation): take a prompt, the teacher answers it in archaic English, save the pair. Training the student on these pairs is SFT. Only prompts are needed from the internet, not prompt and answer pairs.

## Checking quality

We can both read archaic English, so the human A/B works. Add two automatic checks:
- Rule check (script): count archaic markers, and catch grammar errors such as "thou has" or "you hast".
- LLM judge with a fixed rubric: is it archaic, is it a caricature, does it keep the meaning, is the answer correct.

## Learning track: methods to compare

Change one thing at a time.

| Step | Method | Compared against | Measure |
|---|---|---|---|
| 1 | SFT with LoRA (16-bit) on LFM3 and Qwen3.5-2B, same 9B-teacher data, same settings | each other, and both prompted base models | A/B, rule check, judge, meaning |
| 2 | Teacher comparison on the winner: 9B teacher data vs self-distillation data | step 1 | is a bigger teacher worth it? |
| 3 | SFT with QLoRA (4-bit) on the winning model | step 1 LoRA | GPU memory, speed, quality |
| 4 | DPO: pairs of a good archaic answer vs a bad one (modern, caricature, wrong grammar) | step 1 or 3 | rule check, judge, A/B |
| 5 | Logit distillation, stretch: Qwen3.5-9B into Qwen3.5-2B (same tokenizer, so this works; not into LFM3) | step 1 | quality per model size |

Dropped for now: RL (GRPO), too much for this project; later. Continued pretraining on raw Shakespeare, not needed.

Notes:
- SFT is the category. LoRA and QLoRA are cheap ways to do it. DPO and RL learn from preferences or rewards instead of copying answers.
- Two kinds of distillation: response distillation (the student copies the teacher's words; steps 1 and 2) and logit distillation (the student copies the teacher's probabilities for every token; step 5). Logit distillation needs the same tokenizer, so only Qwen into Qwen.
- Self-distillation: same model as teacher, with a style prompt; the student learns to keep the style without the prompt.
- Full fine-tuning does not fit 8 GB at this size (roughly 25 GB or more). Only on a rented GPU.

## Machines

Kevin's laptop: RTX 4060, 8 GB. Backup: Kaggle notebooks (free GPU, weekly hour quota; verify phone numbers for internet access). More: rent a GPU by the hour (Colab, RunPod, Vast.ai or similar).

## Risks

| Risk | What to do |
|---|---|
| Teacher writes a caricature ("forsooth" everywhere, "-eth" on everything) | good few-shot examples; rule check filter; read 100 by hand |
| Self-distillation copies the student's own errors ("Harken well" opener, "Thee knowest") | rule check filter; that is exactly what step 2 measures |
| The model forgets how to answer properly | keep 10 to 20 percent plain English pairs; meaning check on the test set |
| 8 GB runs out of memory | batch size 1 with gradient accumulation, max length 512, QLoRA, or Kaggle |
| Not enough hours | cut stretch goals first, never cut the blind test |
