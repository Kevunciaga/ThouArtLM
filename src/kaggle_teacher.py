"""Run the Qwen3.5-9B teacher on a Kaggle GPU (T4 or P100, 16 GB).

In a Kaggle notebook (Accelerator: GPU, Internet: on):

    !git clone https://github.com/Kevunciaga/ThouArtLM.git
    %cd ThouArtLM
    !pip install -q transformers==5.27.1 accelerate bitsandbytes datasets
    !python src/kaggle_teacher.py test              # 10 test prompts, zero-shot and few-shot
    !python src/kaggle_teacher.py generate 500      # training data, add --few-shot to use the examples

Outputs go to /kaggle/working (or ./out when not on Kaggle). Generation appends to the file as it goes,
so a timeout loses at most one batch; rerunning skips prompts that are already done.
"""

import json
import os
import random
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, os.path.dirname(__file__))
from baseline import PROMPTS as TEST_PROMPTS, cell  # noqa: E402
from teacher_test import FEW_SHOT, SYSTEM, TEACHER, build_messages  # noqa: E402

TEACHER = os.environ.get("TEACHER", TEACHER)  # override for a local dry run with a small model
OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "out"
BATCH = 8
MAX_NEW = 250
# Dolly categories that need no reference passage
CATEGORIES = {"open_qa", "general_qa", "brainstorming", "creative_writing", "classification"}
N_HELD_OUT = 40  # Dolly prompts kept for the test set, never trained on
N_EVAL_EXTRA = 150  # more test prompts from the end of the pool (with the 10 hand-written: 200), never trained on


def load_teacher():
    tok = AutoTokenizer.from_pretrained(TEACHER)
    tok.padding_side = "left"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16  # T4 has no fast bf16
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(TEACHER, quantization_config=quant, device_map="auto")
    print(f"loaded {TEACHER}, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB GPU, dtype {dtype}", flush=True)
    return tok, model


def answer_batch(tok, model, prompts, few_shot):
    texts = [
        tok.apply_chat_template(build_messages(p, few_shot), add_generation_prompt=True,
                                enable_thinking=False, tokenize=False)
        for p in prompts
    ]
    inputs = tok(texts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=False, repetition_penalty=1.05)
    new = out[:, inputs["input_ids"].shape[1]:]
    return [tok.decode(row, skip_special_tokens=True).strip() for row in new]


def run_test(tok, model):
    for few_shot in (False, True):
        mode = "few-shot" if few_shot else "zero-shot"
        start = time.time()
        replies = []
        for i in range(0, len(TEST_PROMPTS), BATCH):
            replies += answer_batch(tok, model, TEST_PROMPTS[i:i + BATCH], few_shot)
        seconds = time.time() - start
        path = os.path.join(OUT_DIR, f"teacher_test_{mode}.md")
        lines = [f"# Teacher test: {TEACHER}, 4-bit, {mode}", "",
                 f"{seconds:.0f} s for {len(TEST_PROMPTS)} prompts, batch {BATCH}.", "",
                 "| Prompt | Answer |", "|---|---|"]
        lines += [f"| {cell(p)} | {cell(r)} |" for p, r in zip(TEST_PROMPTS, replies)]
        open(path, "w").write("\n".join(lines) + "\n")
        print(f"wrote {path} in {seconds:.0f} s", flush=True)


def shuffled_dolly():
    from datasets import load_dataset

    rows = load_dataset("databricks/databricks-dolly-15k", split="train")
    excluded = {p.lower() for p in TEST_PROMPTS} | {q.lower() for q, _ in FEW_SHOT}
    prompts = sorted({
        r["instruction"].strip() for r in rows
        if r["category"] in CATEGORIES and not r["context"].strip()
        and 10 <= len(r["instruction"]) <= 300 and r["instruction"].strip().lower() not in excluded
    })
    random.Random(42).shuffle(prompts)
    return prompts


def dolly_prompts():
    """(held-out test prompts, training pool). The pool stops before the last N_EVAL_EXTRA prompts;
    earlier pool indices are unchanged, so pool[:800] and pool[800:1600] are the same as before."""
    prompts = shuffled_dolly()
    return prompts[:N_HELD_OUT], prompts[N_HELD_OUT:-N_EVAL_EXTRA]


def eval_prompts():
    """All Dolly test prompts: the original 40 held out, then the 150 kept back from the end."""
    prompts = shuffled_dolly()
    return prompts[:N_HELD_OUT] + prompts[-N_EVAL_EXTRA:]


def run_generate(tok, model, n, few_shot):
    held_out, pool = dolly_prompts()
    with open(os.path.join(OUT_DIR, "test_prompts.jsonl"), "w") as f:
        for p in held_out:
            f.write(json.dumps({"prompt": p}) + "\n")
    path = os.path.join(OUT_DIR, "train.jsonl")
    done = set()
    if os.path.exists(path):
        done = {json.loads(line)["prompt"] for line in open(path)}
    todo = [p for p in pool[:n] if p not in done]
    print(f"{len(done)} done, {len(todo)} to go, few_shot={few_shot}", flush=True)
    start = time.time()
    with open(path, "a") as f:
        for i in range(0, len(todo), BATCH):
            batch = todo[i:i + BATCH]
            for p, r in zip(batch, answer_batch(tok, model, batch, few_shot)):
                f.write(json.dumps({"prompt": p, "answer": r, "teacher": TEACHER, "few_shot": few_shot}) + "\n")
            f.flush()
            done_now = i + len(batch)
            rate = done_now / (time.time() - start)
            print(f"{done_now}/{len(todo)}, {rate * 60:.0f} per minute", flush=True)
    print(f"wrote {path}")


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    mode = sys.argv[1] if len(sys.argv) > 1 else "test"
    tok, model = load_teacher()
    if mode == "test":
        run_test(tok, model)
    elif mode == "generate":
        n = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 500
        run_generate(tok, model, n, few_shot="--few-shot" in sys.argv)
    else:
        sys.exit(f"unknown mode {mode}, use test or generate")
