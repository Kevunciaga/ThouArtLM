# Plan: holiday build

Partner session. Kevin builds the pipeline, the friend is the authority on the language. Goal: arrive with everything ready, so the holiday days go to training, listening to outputs and fixing them, not to setup.

## Definition of done (end of holiday)

1. A LoRA fine-tune of a small open model that answers everyday questions in Jamaican Patois.
2. A fixed test set of 40 prompts that were never used in training.
3. A blind A/B result, judged by the friend: base model told to "answer in Patois" vs the fine-tune. Plus a meaning check: does the Patois answer still say what the English answer said?
4. A short write-up (one page): what we did, 5 good and 5 bad outputs, what the friend would fix next.

Stretch only if time is left: a second training round on the friend's corrections.

## Roles

| Who | Owns |
|---|---|
| Kevin | environment, data pipeline, training, eval harness, write-up |
| Friend | style guide, hand-checking data, test prompts, blind judging, saying "no one talks like that" |

The friend's ear is the quality bar. Without it we only measure "looks like Patois to a model".

## Open items (answer before leaving)

- Dates: which days are you both free, and for how many hours a day?
- Friend's machine: does it have an NVIDIA GPU? If not, we use only Kevin's laptop (RTX 4060, 8 GB). Bring the charger and a second screen cable if possible.
- Which Patois? Written Patois has no single standard. Decide with the friend: Jamaican Patois as the friend speaks it, informal chat register, light spelling convention (for example "mi", "yuh", "wah gwaan"). Write the rules in `data/style_guide.md` (local, not committed until the friend agrees).
- Terms: check the terms of whichever large model writes the rewrites, and of the source dataset, before training on the output. Anthropic and OpenAI terms both have limits on using outputs to train other models; read them, or use an open-weight model for the rewrites, or have the friend write more of it by hand. Decide before generating data.
- Budget: a hard cap for API cost for the data rewrite (suggest a small number, set it before starting).

## Choices (defaults, change if a reason shows up)

| Choice | Default | Why |
|---|---|---|
| Base model | Qwen2.5-1.5B-Instruct (fallback 0.5B if memory fails, 3B if it is easy) | fits 8 GB with QLoRA, instruct template already built in |
| Method | QLoRA with TRL `SFTTrainer`, LoRA rank 16 | the Hugging Face course chapter 11 recipe |
| Source of English Q&A | `databricks-dolly-15k` (human-written, open licence) | clean licence, short answers, varied topics |
| Data size | 1,500 to 3,000 pairs | enough to change style, small enough to check by hand |
| Hand-checked | 100 pairs by the friend, rated 1 to 5 for "sounds real" | this is also the filter: drop what scores 1 to 2 |
| Tracking | a CSV of every run: settings, loss, friend's verdict | keeps the story honest |

## Phase 1: before travel (about 6 to 8 hours in total, keep it capped)

A2 and A3 still come first on the learning plan. Spend only the slots below on this.

| Step | Output | Time |
|---|---|---|
| 1. Look for existing Patois text and Patois-English pairs; check licences | a list in `notes/sources.md` | 1 h |
| 2. Draft the style guide with 10 example sentences and send to the friend now, by message, for early corrections | `style_guide.md` v0 | 1 h |
| 3. Write the data script: reads Dolly, picks 3,000 short pairs, sends answers for rewrite, writes `train.jsonl` and `test_prompts.jsonl` (40 prompts held out first) | `src/make_data.py` | 2 h |
| 4. Run it on 20 pairs, read them, fix the rewrite prompt; then run the full batch | 3,000 pairs, local | 1 h |
| 5. Training script on a tiny set (50 pairs, 20 steps) to prove the setup works end to end | `src/train.py` | 2 h |
| 6. Download the model weights, datasets and wheels so nothing needs a good connection at home | offline-ready | 30 min |
| 7. Eval skeleton: script that runs the base model and the fine-tune on the 40 test prompts and writes a side-by-side sheet with random A/B order | `src/eval.py` | 1 h |

Rule from the plan: data work capped at 2 to 3 days. Here it is capped at the hours above. If the rewrite quality is bad after step 4, stop and bring the 20 examples to the friend rather than tuning prompts alone.

## Phase 2: on site

**Day 1: language and data.**
1. Friend reads 20 random pairs and rates 1 to 5. Read the low ones aloud and write down why they sound wrong.
2. Update the style guide and the rewrite prompt from those notes.
3. Regenerate the weak part of the data. Friend rates 100 pairs total. Keep only 4 to 5.
4. First short training run (about 30 to 60 minutes) while the friend writes 40 test prompts, 10 each: greetings and small talk, advice, explaining something, a short story or joke.

**Day 2: train and listen.**
1. Full training run. Save the adapter.
2. Run the 40 test prompts on the base model (with a Patois instruction) and the fine-tune.
3. Friend reads the sheet blind (A/B shuffled) and picks the better one, with a one-line reason for each.
4. Read the failure reasons, group them into 3 to 5 types (too English, caricature, wrong words, lost the meaning).

**Day 3: fix and repeat.**
1. Change one thing aimed at the top failure type: more data of that kind, friend's hand-written answers, a different learning rate or rank.
2. Retrain, rerun the same 40 prompts, compare with day 2.
3. Meaning check: for 20 prompts, the friend or Kevin compares the English answer and the Patois answer and marks "same meaning, mostly, no".

**Day 4 (or last day): write-up.**
One page, the A/B table, the best and worst outputs, the next steps. Kevin keeps the repo, the friend gets a copy of the outputs and the style guide.

## Risks

| Risk | What to do |
|---|---|
| Rewritten Patois sounds like a caricature or like English with "mi" swapped in | friend's examples go into the rewrite prompt as few-shot; hand-check is the filter |
| The model forgets how to answer properly | keep 10 to 20 percent of the data as plain English pairs; check the meaning on the test set |
| 8 GB runs out of memory | batch size 1 with gradient accumulation, shorter max length (512), or the 0.5B model |
| Not enough hours | cut stretch goals first, never cut the blind test |
| Dataset or model terms block sharing | keep everything private; do not publish the model or the data until the terms are checked |

## Not yet decided

- Whether to publish the adapter (needs terms check and the friend's okay).
- Whether to put a speaker's name in the write-up (ask the friend).
- Whether to evaluate with an LLM judge too. Decide on site, only after the human A/B is done, so the human result is not influenced by it.
