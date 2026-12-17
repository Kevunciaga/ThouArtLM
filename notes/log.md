# Log

## 2026-12-12: environment

- Machine: RTX 4060 Laptop GPU, 8 GB. Python 3.12.3, venv in `.venv/`.
- Versions: torch 2.15.0+cu132, transformers 5.27.1, trl 1.20.0, peft 0.22.0, bitsandbytes 0.51.0, datasets 5.2.0, accelerate 1.16.0. Full list in `requirements.txt`.
- GPU check: `torch.cuda.is_available()` is True.

## 2026-12-12: both models load and reply (`src/smoke_test.py`)

| Model | Params | GPU memory (bf16) | Reply |
|---|---|---|---|
| LFM3-1.7B | 1.73B | 3.5 GB | works |
| Qwen3.5-2B | 1.88B | 4.0 GB | works |

- LFM3 bug: with `trust_remote_code=True`, the model's own code breaks the cache in transformers 5.27.1. First token fine, then `####` forever. Proof: `use_cache=False` gives a normal answer. Fix: load with the native transformers code (`trust_remote_code=False`, the default). Do this in every script.
- Qwen3.5 warns that `flash-linear-attention` and `causal_conv1d` are missing, so it runs slow PyTorch fallbacks. Fine for now; check speed before long training runs.
- Both made up facts about Jamaica (Qwen: a "red saltire" flag, wrong). Small models, expected; not what we are training for.

## 2026-12-12: baseline, base models told to answer in Patois (`src/baseline.py`)

10 test prompts, system prompt "Always answer in Jamaican Patois", greedy decoding. Full answers in `notes/baseline_patois.md`. These 10 prompts are test prompts: keep them out of training.

- Neither model speaks Patois. Both answer in standard English with American slang ("Yo!", "chillin'", "ya", "gonna").
- LFM3: every answer opens with "Yo!". One answer ends "Note: I'm speaking in Jamaican Patois as requested", which it is not. One answer leaks a `</think>` tag even with thinking off.
- Qwen3.5-2B: same, with "Waah!" added. Longer answers, often cut off at 150 tokens.
- Both make up Jamaican facts (LFM3: "bammy (that sweet plantain bread)", bammy is cassava bread; beaches that do not exist).
- Good news for the project: the gap is large, so a fine-tune that works will be easy to see.

## 2026-12-12: switch from Patois to archaic English

- Written Patois is scarce (largest open set: 650 sentences), neither of us can judge it, and the baseline showed small models cannot write it.
- Anthropic's Usage Policy bans training on Claude outputs, so Claude cannot be the teacher. A teacher model that barely speaks Patois would give poor data.
- Archaic English: lots of public-domain text (Shakespeare), an open teacher (Qwen3.5-9B) can write it, and we can both read it. Same skills to learn.
- Patois is parked; notes stay in `notes/sources.md`.

## 2026-12-12: baseline in archaic English (`src/baseline.py`, answers in `notes/baseline.md`)

Same 10 test prompts, system prompt asking for Early Modern English (thou, thee, hath, doth, art), greedy decoding.

- Unlike Patois, both models already do the style fairly well when told to.
- LFM3: opens 8 of 10 answers with "Harken well, good sir or maid!". Grammar slips: "What matter dost thine ask", "ignorateth", "firste". Content slips: "take a fresh egg from the cartridge", "pour the egg into the pot".
- Qwen3.5-2B: more varied, but preachy ("Thou shalt not...") and drifts from the question (rain: invents a storm instead of saying it cannot know). Grammar slips: "Thee knowest", mixes "you" and "thou".
- So the fine-tune has to beat a decent prompted baseline. Targets: the style with no system prompt, correct thou/thee grammar, no stock opener, and answers as correct as plain English ones.
- Hint for the teacher: if 2B models do this well, Qwen3.5-9B is likely good enough.

## 2026-12-13: teacher test, Qwen3.5-9B 4-bit on Kaggle T4 (`notes/teacher_test_*.md`)

The 9B does not fit the laptop (about 8 GB at 4-bit: its 248k-word embedding tables stay 16-bit), so it ran on Kaggle.

| | Zero-shot | Few-shot (3 examples) |
|---|---|---|
| Rule check pass rate | 0.7 | 0.7 |
| Archaic words per 100 | 7.5 | 9.1 |
| Time for 10 prompts | 306 s | 165 s |

- Far better than the 2B: correct "thou askest", "it boileth", "thou needest", facts right (Rayleigh scattering, egg times), no stock openers, no "good sir".
- Few-shot wins: shorter, more concrete and more helpful. Zero-shot preaches and pads ("Thou must first consider thy own nature...").
- Both still slip: few-shot "My friend" answer mixes "you" and "thou"; both invent directions to a beach. The rule check filter drops the first kind.
- Decision: few-shot for the training data.

## 2026-12-13 night: first real fine-tunes, Qwen3.5-2B as teacher (self-distillation)

While the 9B data generates on Kaggle, a dry run of the whole method with a weaker teacher: Qwen3.5-2B, prompted (zero-shot), answered 1,200 Dolly prompts (`data/selfdistill_qwen2b.jsonl`, 75 answers per minute on the laptop). Students trained on the answers that pass the rule check, with no system prompt. Eval: 50 test prompts (10 hand-written + 40 held-out Dolly, `data/test_prompts.jsonl`), no system prompt for the tuned model. Files: `notes/eval_*.md`, blind sheets `notes/ab_*.md`.

Training: LoRA rank 16, 2 epochs, lr 2e-4, about 1.5 min per run on the laptop.

| Run | Pairs | Peak GPU | Loss | Rule-check pass rate, tuned (no prompt) | Base, prompted |
|---|---|---|---|---|---|
| v1 Qwen3.5-2B, self-distilled | 327 | 4.5 GB | 1.17 to 0.45 | 0.24 | 0.34 |
| v1 LFM3 from Qwen 2B answers | 327 | 4.2 GB | 1.85 to 1.13 | 0.22 | 0.02 |
| v2 Qwen3.5-2B, self-distilled | 216 | 4.5 GB | 1.16 to 0.49 | **0.52** | 0.34 |
| v2 LFM3 from Qwen 2B answers | 216 | 4.2 GB | 1.82 to 1.17 | **0.48** | 0.02 |
| v2 LFM3, QLoRA | 216 | 1.9 GB | 1.90 to 1.21 | 0.36 | 0.02 |

(v1 pass rates re-scored with the stricter rule check.)

What it shows:
- Both students learned the style with no prompt at all: base with no prompt scores 0.0, tuned 0.5.
- Self-distillation copies the teacher's tics. v1 learned the 2B's "Thou shalt know that..." / "Thou knowest that..." opener (26 and 34 of 50 answers). Fix: the rule check now flags that opener; v2 drops those pairs (216 kept instead of 327) and the tic is gone (1 and 0 of 50). Lesson: filter the data for tics, or the student learns them.
- Qwen's loss is much lower than LFM3's: it is learning its own outputs (self-distillation), LFM3 is learning another model's.
- Content is still weak, as the 2B teacher was: "What is a narcissist?" gets "Thou art a man who..." (calls the reader the narcissist), and LFM3 boils an egg "upon a hot stone". The 9B teacher data should fix this.
- QLoRA: less than half the GPU memory (1.9 vs 4.2 GB), same time, lower pass rate (0.36 vs 0.48). Caveat: eval loads the base in 16-bit with the adapter trained on the 4-bit base; a fairer QLoRA eval loads the base in 4-bit too.
- Laptop is enough for training: each run is under 2 minutes. Kaggle is only needed for the 9B teacher.

Next: same runs on the 9B data (`data/train.jsonl` from Kaggle), then the blind A/B.

## 2026-12-13 morning: students trained on the 9B teacher's answers

Kaggle output: 800 few-shot answers from Qwen3.5-9B (`data/train_9b_fewshot.jsonl`). Only 275 pass the rule check (0.34). 508 of the failures are plain modern English, mostly on fact questions; 17 mix thou and you. The teacher test (0.7) was on chatty prompts, and Dolly is mostly fact questions, where the teacher drops the style.

Same training and eval as the 2B runs (LoRA rank 16, 2 epochs, 50 test prompts, no prompt for the tuned model).

| Run | Pairs | Peak GPU | Loss | Rule-check pass rate, tuned (no prompt) | Archaic words per 100 |
|---|---|---|---|---|---|
| Qwen3.5-2B from 9B | 275 | 4.5 GB | 1.95 to 1.14 | 0.34 | 3.8 |
| LFM3 from 9B | 275 | 4.2 GB | 2.18 to 1.41 | 0.36 | 4.1 |
| (v2 Qwen3.5-2B self-distilled) | 216 | 4.5 GB | 1.16 to 0.49 | 0.52 | 6.7 |
| (v2 LFM3 from 2B) | 216 | 4.2 GB | 1.82 to 1.17 | 0.48 | 7.9 |

What it shows:
- The rule check prefers the 2B-taught students, but it only counts archaic words and grammar. The 9B-taught students write lighter archaic ("possesseth", "thou mayst") with more correct content: Qwen now defines a narcissist correctly, where the 2B-taught one called the reader one.
- LFM3 from 9B still gets facts wrong (cracks the egg before boiling it at "150 degrees Fahrenheit"). Qwen from 9B is right.
- The rule check alone cannot pick the winner. Next: blind A/B (`notes/ab_qwen2b_from_9b.md`, `notes/ab_lfm3_from_9b.md`).

### First-pass A/B judgement (by Claude Code, not blind)

Claude Code judged both A/B sheets: tuned (no prompt) vs base given the archaic prompt, for style, grammar and a correct, helpful answer. Not fully blind: it had seen the key for a few Qwen rows, and the LFM3 base is easy to spot by its "Hark, good sir or maid" opener. Our own blind picks are still the real test.

| Student (9B data) | Tuned wins | Tuned wins, excluding near-ties (both wrong) | Hand-written 10 |
|---|---|---|---|
| Qwen3.5-2B | 38 of 50 | 32 of 41 | 10 of 10 |
| LFM3-1.7B | 32 of 50 | 29 of 41 | 8 of 10 |

Notes:
- Tuned wins come from no stock opener, no "good sir", shorter and more direct answers.
- Facts are weak for all four models on trivia: wrong NATO member, invented Nobel winners, Electro called DC, wrong Super Bowl lists, wrong Taylor Swift albums. Fine-tuning a 2B model does not add knowledge.
- LFM3 tuned keeps some factual mistakes the base gets right (sky colour physics reversed, Sweden as newest NATO member, evergreen plants).

## 2026-12-13: LoRA vs QLoRA on Qwen3.5-2B, 9B data, fair eval

QLoRA eval now loads the base in 4-bit, as in training (`src/eval.py --qlora`). Same data (275 pairs), same settings.

| Run | Peak GPU (training) | Time | Loss | Pass rate, tuned | Archaic per 100 | Grammar errors |
|---|---|---|---|---|---|---|
| LoRA (16-bit base) | 4.46 GB | 1.7 min | 1.95 to 1.14 | 0.34 | 3.8 | 2 |
| QLoRA (4-bit base) | 2.29 GB | 1.7 min | 2.01 to 1.19 | 0.32 | 3.7 | 2 |

QLoRA halves the memory for the same time and almost the same quality. Answers are close to the LoRA ones, often near word for word (NATO, narcissist). Some drift to modern English ("possesses" where LoRA wrote "possesseth"). On a 2B model the memory saving is not needed on the laptop; on the 9B it would be the difference between fitting and not.

## 2026-12-13: DPO on Qwen3.5-2B

Setup:
- Start point: SFT LoRA (`runs/qwen2b_from_9b`) merged into the base, saved as `runs/qwen2b_sft_merged`. A new LoRA adapter is trained with DPO on top. With PEFT, the reference model is the merged model with the new adapter off, so the reference is the SFT model.
- Pairs (`src/dpo_pairs.py`): 800 fresh Dolly prompts (not the 800 SFT prompts, not the test set). The SFT model wrote 4 answers each, no prompt, temperature 0.8. Rule check picks chosen = most archaic passing answer, rejected = least archaic failing answer; cut-off answers dropped. 399 pairs kept. Chosen 7.6 archaic words per 100, rejected 1.9.
- Training (`src/dpo.py`): DPO sigmoid loss + 0.2 x SFT loss on chosen, beta 0.1, LoRA rank 16, batch 16.

| Run | lr | Epochs | Time | Final reward accuracy | Final margin |
|---|---|---|---|---|---|
| v1 | 5e-6 | 1 | 2.0 min | 0.69 | 0.02 |
| v2 | 5e-5 | 2 | 4.0 min | 1.00 | 3.99 |

v1 barely moved (too low a learning rate for LoRA). v2 eval, 50 test prompts, no prompt ("base" here is the SFT model):

| Model | Pass rate | Archaic per 100 | Grammar errors |
|---|---|---|---|
| SFT (no prompt) | 0.32 | 3.6 | 1 |
| SFT + DPO (no prompt) | **0.90** | 14.6 | 4 |

What it shows:
- DPO fixed the drift into modern English: pass rate 0.32 to 0.90.
- It overshoots. "-eth" words went from 109 to 265 across the 50 answers, and 4 answers use made-up forms ("I ameth", "beeth"). Reward accuracy hit 1.0 by step 32: the pairs are easy, and DPO is optimising the same rule check we score with, so the rule-check number flatters it (reward hacking).
- Facts are unchanged or worse (NATO answer got stranger). DPO shapes style, not knowledge.
- Next: add the fake forms to the rule check as errors, rebuild pairs so they count against an answer, retrain with fewer steps or a lower lr, and judge by reading, not only by the rule check.

### DPO v3: stricter rule check, natural-density pairs

Rule check changes (`src/rule_check.py`): made-up forms are errors ("ameth", "beeth", "iseth"...), "he/she/it" + "-est" is an error ("it makest"), more than 18 archaic words per 100 counts as overdone.

Pair changes (`src/dpo_pairs.py`): chosen = passing answer nearest 8 archaic words per 100 (not the most archaic); rejected = an answer with a real mistake if any (85 of 417), else the most modern. All samples saved to `data/dpo_pairs_v2_samples.jsonl`. Training: lr 2e-5, 2 epochs, 4.3 min. Final reward accuracy 0.97, margin 0.85 (v2: 1.0 and 3.99).

All scored with the new, stricter rule check, 50 test prompts, no prompt:

| Model | Pass rate | Archaic per 100 | Grammar errors | Made-up forms | "-eth" words |
|---|---|---|---|---|---|
| SFT | 0.32 | 3.6 | 1 | 0 | 109 |
| DPO v2 (lr 5e-5, most-archaic chosen) | 0.64 | 14.6 | 7 | 5 | 265 |
| DPO v3 (lr 2e-5, natural chosen) | 0.50 | 7.2 | 3 | 0 | 162 |

v3 reads most like the 9B teacher (about 9 per 100): more archaic than SFT, no made-up forms, no caricature. v2 still scores higher on pass rate but reads as caricature. Answers stay close to SFT in content (narcissist answer almost word for word); facts unchanged (Georgia mascot still wrong). Keep v3 as the DPO result.

### Logit distillation vs plain SFT, same 687 answers

Teacher pass on Kaggle (`src/kaggle_logits.py`): Qwen3.5-9B in 4-bit, with the archaic system prompt and 3 examples, read 687 answers (`distill/pairs.jsonl`: 270 of its own passing answers, 417 DPO v2 chosen answers) and saved its top 20 next-token log-probabilities at every answer position. 86,853 positions. The written token is in the 9B's top 20 at 97% of positions and is its first choice at 71%; the top 20 hold 97% of its probability on average.

Student (`src/distill_logits.py`): Qwen3.5-2B, LoRA r16, bare question with no system prompt, same answer tokens. Two runs, identical except for the loss:
- logits: KL between the 9B's top 20 (renormalised) and the student's full-vocabulary probabilities.
- hard: plain SFT loss on the written tokens.
The loss is computed 64 answer positions at a time (checkpointed), because the full 248k-vocabulary table did not fit next to the model on the 8 GB laptop GPU. Peak 4.36 GB, 6.1 min each, 86 steps (2 epochs, batch 16).

| Run | KL to teacher, start to end | SFT loss, start to end |
|---|---|---|
| logits | 1.48 to 0.64 | 2.02 to 1.22 |
| hard | 1.48 to 1.20 | 2.02 to 0.83 |

Each run gets good at what it is trained on: the logits run thinks more like the 9B, the hard run copies the written words more exactly.

Eval, 50 test prompts, no prompt, stricter rule check:

| Model | Pass rate | Archaic per 100 | Grammar errors | Overdone |
|---|---|---|---|---|
| Base + archaic prompt | 0.30 | 5.9 | 7 | 2 |
| SFT on 275 9B answers | 0.32 | 3.6 | 1 | 0 |
| hard (SFT on 687 answers) | 0.44 | 4.9 | 1 | 1 |
| logits (KL on 687 answers) | 0.42 | 4.9 | 1 | 0 |
| DPO v3 | 0.50 | 7.2 | 3 | 2 |

What it shows:
- Logits and hard are the same within noise (50 prompts, about plus or minus 7 points). On this style task, the teacher's probabilities added nothing measurable over its written words.
- Both beat SFT on 275 answers by about 10 points. The difference is the data (687 answers instead of 275, many of them picked by the same rule check we score with), not the loss.
- Facts are still wrong in both (egg boiling times are nonsense). Style moves, knowledge does not.
- A first eval by mistake used only the 10 built-in prompts (both 0.9). Always pass `--test-file data/test_prompts.jsonl`.

### Real -eth / -est word list from the KJV and Shakespeare

`src/make_wordlist.py` reads Project Gutenberg #10 (King James Bible) and #100 (Complete Works of Shakespeare), both public domain, and writes every -eth / -est word to `wordlists/archaic_eth_est.txt` (1,326 words). The rule check now sorts each -eth / -est word:
- ordinary modern word ("priest", "largest", "northwest", from `/usr/share/dict/words`): not archaic
- in the KJV or Shakespeare, or a modern verb with the old ending ("chargeth", "listeneth"): real, counts as archaic
- ending stuck on a verb that never takes it ("beeth", "ameth", "havest"): error
- an e too many ("hopeeth", "serveeth", "seeeth"): error
- anything else ("fluctueth"): counts for nothing, so made-up words earn no style points

Two words on the old hand-made fake list are real: "willeth" (Romans 9:16) and "beest" ("if thou beest he").

Re-scored with the new check (50 test prompts, tuned, no prompt): SFT 0.34 to 0.32, DPO v2 0.64 to 0.60, DPO v3 0.50, hard 0.44, logits 0.42 (unchanged). It mostly catches misspellings the old check missed. 41 of the 687 answers in `distill/pairs.jsonl` now fail, mostly for misspelt forms.

### Two judges, baseline on the 200-prompt test set

`src/kaggle_judge.py` on Kaggle (T4 x2, 4-bit), 1,350 answers, about 4 h 55 min in all (Qwen3.5-9B about 1 h 50 min, Gemma 4 12B about 8 answers a minute). Every reply parsed. Scores are 1 to 5; "good" means all three scores are 4 or more; "both good" means both judges say good.

| Source | n | Rule check pass | Qwen good | Gemma good | Both good |
|---|---|---|---|---|---|
| control: modern answers | 100 | 0.00 | 0.00 | 0.00 | 0.00 |
| control: DPO v2 answers | 50 | 0.60 | 0.52 | 0.72 | 0.52 |
| Base Qwen 2B + archaic prompt | 200 | 0.30 | 0.38 | 0.57 | 0.33 |
| SFT on 275 answers | 200 | 0.35 | 0.32 | 0.54 | 0.28 |
| logits (KL on 687 answers) | 200 | 0.38 | 0.36 | 0.53 | 0.33 |
| hard (SFT on 687 answers) | 200 | 0.46 | 0.41 | 0.62 | 0.35 |
| SFT merged + archaic prompt (DPO v3 start) | 200 | 0.50 | 0.48 | 0.65 | 0.42 |
| DPO v3 | 200 | 0.57 | 0.52 | 0.69 | 0.45 |

The judges agree on good or not good for 73% of answers. Full table with style, grammar and helpful means: `python src/kaggle_judge.py report judge/judged.jsonl`.

What it shows:
- Both judges reject modern English every time (style about 1.0). They are not rubber stamps.
- Neither judge catches made-up or misspelt -eth / -est words well. On the 30 answers with such words, Gemma still calls 70% good and its grammar score is the same as on clean answers (4.4 vs 4.5). Qwen calls 33% good, grammar 3.3 vs 3.5. Gemma is the more lenient judge overall. So the data filter keeps all three: rule check plus both judges.
- The DPO v2 control is not a clean "bad" control: many of those answers are fine, only some have the "beeth" and "ameth" kind.
- Qwen as a judge marks modern answers low on helpful too (1.7 against Gemma's 3.1), so its helpful score is mixed up with style.
- The order of the models is the same as with the rule check. DPO v3 is best at 0.45 both good. Its gain over its own start (0.42) is within noise; its gain over the base model with the prompt (0.33) is about at the edge of noise for n = 200.
- The target is 0.70 both good. The best model is at 0.45, so better data (step 5) has a gap of about 25 points to close.

### Ceiling check: helpful only, plain modern answers vs DPO v3

`python src/kaggle_judge.py judge-plain` on Kaggle, 400 answers, both judges, helpful score only (style ignored). Same 200 prompts.

| Answers | Qwen 4+ | Gemma 4+ | Both 4+ |
|---|---|---|---|
| Base Qwen 2B, plain modern English | 0.52 | 0.54 | 0.46 |
| DPO v3, archaic | 0.66 | 0.62 | 0.56 |

Not a clean ceiling. Eval generation stops at 250 new tokens, and the plain answers are long (median 169 words against 103 for DPO v3), so 129 of 200 plain answers are cut off mid-sentence and the judges mark them down. On the 55 prompts where the plain answer finished, plain scores 0.55 and DPO v3 scores 0.49, which is level within noise (n = 55).

What it shows:
- Archaic training does not make answers less helpful: it is equal to plain when the answer is complete.
- The helpful score for a 2B model is about 0.5 to 0.55 on this rubric, so "both judges good on all three scores" cannot reach 0.70 by style work alone. Helpfulness has to move (better teacher answers, filtering on helpful), or the target has to drop.
- The helpful-only prompt is stricter than the three-score prompt: DPO v3 got 0.65 helpful before and 0.56 now, so numbers from the two prompts cannot be compared.
- A length limit on generation changes what a judge sees. Judge only finished answers, or set the limit high enough.

### Judges against the rule check: 10 answers read by hand

Base Qwen 2B + archaic prompt: 90 of 200 answers get style and grammar 4+ from both judges but fail the rule check. I read 10 at random (seed 1).

- 7 of 10: the rule check is right. Archaic only in the first sentence, then plain modern English (1.6 to 2.2 archaic words per 100, one with 0.0); "thou" mixed with "you" (2); "thou know" (1). The judges rate the opening and miss the rest. Several also have wrong facts (Ultron called DC, Azure pools called "database connections", the NFL list refused), which the helpful score is for.
- 3 of 10: the rule check is too strict. Good archaic answers (7.1 per 100 in one) fail only because they open with a stock phrase ("Thou knowest well", "Thou shalt know", "Hark!").

What it shows:
- The 0.70 style-only score of the prompted base model is inflated by judges that read the opening and skim the rest. Fine-tuning's gain is spread through the whole answer, which the judges barely measure.
- Keep all three in the data filter. Judges cannot replace the rule check, and the rule check's stock-opener penalty needs a second look (3 of 10 here).
