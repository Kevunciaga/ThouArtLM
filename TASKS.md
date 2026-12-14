# Tasks

Log every result in `notes/log.md` (date, what we ran, settings, what came out). Commit and push after each step, so Sudarshan sees it.

1. [x] Environment: venv, torch (CUDA), transformers, trl, peft, bitsandbytes, datasets, accelerate. GPU works.
2. [x] Download LFM3-1.7B and Qwen3.5-2B, one reply each.
3. [x] Baseline: rerun `src/baseline.py` with "answer in archaic English" on the 10 test prompts.
4. [x] Terms: confirm the `databricks-dolly-15k` licence: CC BY-SA 3.0, fine. Qwen3.5 is Apache 2.0. Claude is out as teacher (done, see `notes/sources.md`).
5. [x] Style guide `notes/style_guide.md`: rules, teacher prompt, 3 few-shot examples.
6. [x] Teacher test on Kaggle (the 9B does not fit the laptop): `python src/kaggle_teacher.py test`, compare `teacher_test_zero-shot.md` and `teacher_test_few-shot.md`. Read them.
7. [x] Training data on Kaggle: `python src/kaggle_teacher.py generate 800 --few-shot` (800 answers, 275 pass the rule check, `data/train_9b_fewshot.jsonl`). Download `train.jsonl` and `test_prompts.jsonl` into `data/`.
8. [x] Rule check script `src/rule_check.py`: count archaic markers, catch "thou has" and similar errors.
9. [x] First SFT run: `src/train.py` works on LFM3 and Qwen3.5-2B, LoRA and QLoRA (smoke test, 20 steps). Eval: `src/eval.py`.
10. [x] Dry run of the whole method with the 2B as teacher (self-distillation): results in `notes/log.md`.
11. [x] Download Kaggle output into `data/`, train LFM3 and Qwen3.5-2B on the 9B data (`src/train.py`), eval (`src/eval.py`), blind A/B (`notes/ab_*.md`).
12. [x] LoRA vs QLoRA on the winner, fair eval (4-bit base for QLoRA).
13. [x] DPO: v3 (stricter rule check, natural-density pairs) is the keeper, pass rate 0.50 (notes/log.md).
14. [x] Logit distillation: 9B top-20 log-probs on Kaggle (`src/kaggle_logits.py`), 2B trained on them (`src/distill_logits.py`), compared with plain SFT on the same answers (notes/log.md).
