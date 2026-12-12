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
