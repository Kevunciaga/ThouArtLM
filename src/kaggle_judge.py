"""Two model judges score archaic answers: Qwen3.5-9B and Gemma 4 12B, both in 4-bit (Kaggle GPU).

In a Kaggle notebook (Accelerator: GPU T4 x2, Internet: on), one cell:

    !git clone https://github.com/Kevunciaga/ThouArtLM.git
    %cd ThouArtLM
    !pip install -q transformers==5.27.1 accelerate bitsandbytes
    !python src/kaggle_judge.py judge

It scores every file in judge/inputs/ (rows of {"id", "source", "prompt", "answer"}; src/eval.py writes them)
and writes /kaggle/working/judged.jsonl. Download it into judge/, then on the laptop:

    python src/kaggle_judge.py report judge/judged.jsonl

Each judge gives three scores from 1 to 5: style (natural archaic English, not modern, not caricature),
grammar (archaic forms used correctly, no made-up words) and helpful (answers the question, facts right).
An answer is "good" for a judge if all three are 4 or more, and "good" overall only if both judges agree.
Two judges from different families, because a model tends to rate its own family's writing higher, and the
students here are Qwen. Neither judge is the rule check, so a model trained against the rule check cannot
simply game them too.
"""

import json
import os
import re
import shutil
import sys
import time
from collections import defaultdict

JUDGES = {"qwen": "Qwen/Qwen3.5-9B", "gemma": "google/gemma-4-12B-it"}
if os.environ.get("JUDGE_DRY_RUN"):  # local test of the plumbing with a small model, not real judging
    JUDGES = {"qwen": "Qwen/Qwen3.5-2B", "gemma": "Qwen/Qwen3.5-2B"}
OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "out"
INPUTS = os.path.join(os.path.dirname(__file__), "..", "judge", "inputs")
BATCH = 8
GOOD = 4  # every score at least this for "good"

RUBRIC = (
    "You grade answers written in archaic English: the Early Modern English of Shakespeare and the King James "
    "Bible. Read the question and the answer, then give three scores from 1 (bad) to 5 (excellent).\n"
    "style: it reads as natural archaic English from start to end (thou and thee, hath and doth, -eth and -est "
    "verbs), with no modern phrasing slipping in, and it does not overdo it into a caricature.\n"
    "grammar: the archaic forms are used correctly (thou art, thou hast, thou knowest, he hath, it maketh), with "
    "no mistakes such as \"thou has\", \"it makest\" or \"I ameth\", and no made-up words.\n"
    "helpful: it answers the question correctly and usefully, as a good modern answer would. Wrong facts score "
    "low. If the question itself is broken, for example it mentions a list that is missing, score how sensibly "
    "the answer handles that.\n"
    'Reply with only this JSON and nothing else: {"style": n, "grammar": n, "helpful": n}'
)
SCORE = re.compile(r'"?(style|grammar|helpful)"?\s*:\s*([1-5])')


def load_rows(limit=0):
    rows = []
    for name in sorted(os.listdir(INPUTS)):
        if name.endswith(".jsonl"):
            rows += [json.loads(line) for line in open(os.path.join(INPUTS, name))]
    return rows[:limit] if limit else rows


def parse(text):
    scores = {k: int(v) for k, v in SCORE.findall(text)}
    return scores if len(scores) == 3 else None


def run_judge(key, model_id, rows):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16  # T4: fp16
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=quant, device_map="auto")
    model.eval()
    print(f"{key}: loaded {model_id}, {len(rows)} answers", flush=True)
    start = time.time()
    for i in range(0, len(rows), BATCH):
        batch = rows[i:i + BATCH]
        texts = [
            tok.apply_chat_template(
                [{"role": "system", "content": RUBRIC},
                 {"role": "user", "content": f"Question:\n{r['prompt']}\n\nAnswer:\n{r['answer']}"}],
                add_generation_prompt=True, enable_thinking=False, tokenize=False)  # Gemma ignores enable_thinking
            for r in batch
        ]
        inputs = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=40, do_sample=False)
        for r, row in zip(batch, out[:, inputs["input_ids"].shape[1]:]):
            raw = tok.decode(row, skip_special_tokens=True).strip()
            r[key] = parse(raw)
            r[key + "_raw"] = raw
        if (i // BATCH) % 10 == 0:
            done = i + len(batch)
            print(f"{key}: {done}/{len(rows)}, {done / (time.time() - start) * 60:.0f} per minute", flush=True)
    failed = sum(r[key] is None for r in rows)
    print(f"{key}: done in {(time.time() - start) / 60:.1f} min, {failed} replies not parsed", flush=True)
    del model
    torch.cuda.empty_cache()
    if OUT_DIR != "/kaggle/working":
        return
    # Kaggle's disk cannot hold both judges' downloads at once
    cache = os.path.expanduser("~/.cache/huggingface/hub/models--" + model_id.replace("/", "--"))
    shutil.rmtree(cache, ignore_errors=True)


def judge(limit=0):
    rows = load_rows(limit)
    print(f"{len(rows)} answers from {len({r['source'] for r in rows})} sources", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "judged.jsonl")
    for key, model_id in JUDGES.items():
        run_judge(key, model_id, rows)
        with open(path, "w") as f:  # saved after each judge, in case the second one fails
            for r in rows:
                f.write(json.dumps(r) + "\n")
    print(f"wrote {path}")


def is_good(scores):
    return scores is not None and min(scores.values()) >= GOOD


def report(path):
    sys.path.insert(0, os.path.dirname(__file__))
    from rule_check import check, passes

    rows = [json.loads(line) for line in open(path)]
    groups = defaultdict(list)
    for r in rows:
        groups[r["source"]].append(r)
    keys = [k for k in JUDGES if k in rows[0]]
    header = ["Source", "n", "Rule check pass"]
    for k in keys:
        header += [f"{k} style", f"{k} grammar", f"{k} helpful", f"{k} good"]
    header += ["Both good"] if len(keys) == 2 else []
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for source, rs in groups.items():
        n = len(rs)
        cells = [source, str(n), f"{sum(passes(check(r['answer'])) for r in rs) / n:.2f}"]
        for k in keys:
            scored = [r[k] for r in rs if r[k]]
            for part in ("style", "grammar", "helpful"):
                cells.append(f"{sum(s[part] for s in scored) / max(len(scored), 1):.2f}")
            cells.append(f"{sum(is_good(r[k]) for r in rs) / n:.2f}")
        if len(keys) == 2:
            cells.append(f"{sum(is_good(r[keys[0]]) and is_good(r[keys[1]]) for r in rs) / n:.2f}")
        print("| " + " | ".join(cells) + " |")
    if len(keys) == 2:
        both = [r for r in rows if r[keys[0]] and r[keys[1]]]
        agree = sum(is_good(r[keys[0]]) == is_good(r[keys[1]]) for r in both) / max(len(both), 1)
        print(f"\njudges agree on good / not good for {agree:.0%} of {len(both)} answers")
    unparsed = {k: sum(r[k] is None for r in rows) for k in keys}
    print(f"replies not parsed: {unparsed}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "report":
        report(sys.argv[2])
    elif len(sys.argv) > 1 and sys.argv[1] == "judge":
        judge(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    else:
        print(__doc__)
