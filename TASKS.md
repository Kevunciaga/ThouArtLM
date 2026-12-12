# Tasks

Log every result in `notes/log.md` (date, what we ran, settings, what came out). Commit and push after each step, so Sudarshan sees it.

1. [x] Environment: venv, torch (CUDA), transformers, trl, peft, bitsandbytes, datasets, accelerate. GPU works.
2. [x] Download LFM3-1.7B and Qwen3.5-2B, one reply each.
3. [x] Baseline: rerun `src/baseline.py` with "answer in archaic English" on the 10 test prompts.
4. [x] Terms: confirm the `databricks-dolly-15k` licence: CC BY-SA 3.0, fine. Qwen3.5 is Apache 2.0. Claude is out as teacher (done, see `notes/sources.md`).
5. [x] Style guide `notes/style_guide.md`: the rules in PLAN.md plus 2 to 3 few-shot examples for the teacher prompt.
6. [ ] Teacher test: download Qwen3.5-9B, run it 4-bit on the 10 test prompts with the few-shot prompt. Read them.
7. [ ] Data script `src/make_data.py`: hold out 40 test prompts, take Dolly questions, teacher answers them in archaic English, write `train.jsonl`. Start with 20, read them, then 2,000.
8. [ ] Rule check script `src/rule_check.py`: count archaic markers, catch "thou has" and similar errors.
9. [ ] First SFT run: LoRA on LFM3, small set, few steps. Goal: it trains and saves an adapter.
10. [ ] Commit and push the log.
