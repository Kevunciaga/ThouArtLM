"""Compare a fine-tuned adapter against its base model on the test prompts.

    python src/eval.py --model LiquidAI/LFM3-1.7B --adapter runs/lfm3_lora --tag lfm3_lora
    python src/eval.py ... --test-file data/test_prompts.jsonl    # add the 40 held-out Dolly prompts

Three answers per prompt:
- base_prompted: base model with a system prompt asking for archaic English (the bar to beat)
- base_plain:    base model, no system prompt (shows what the fine-tune changed)
- tuned:         base + adapter, no system prompt
Writes notes/eval_<tag>.md (rule check table + all answers) and notes/ab_<tag>.md, a blind A/B sheet of
base_prompted vs tuned in shuffled order. The key that says which side is which goes to data/ab_<tag>_key.json,
so nobody sees it before judging.
"""

import argparse
import json
import os
import random
import sys
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, os.path.dirname(__file__))
from baseline import PROMPTS as TEST_PROMPTS, SYSTEM, cell  # noqa: E402
from rule_check import check, summary  # noqa: E402

BATCH = 8


def generate(tok, model, prompts, system):
    replies = []
    for i in range(0, len(prompts), BATCH):
        batch = prompts[i:i + BATCH]
        texts = []
        for p in batch:
            messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": p}]
            texts.append(tok.apply_chat_template(messages, add_generation_prompt=True,
                                                 enable_thinking=False, tokenize=False))
        inputs = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=250, do_sample=False, repetition_penalty=1.05)
        for row in out[:, inputs["input_ids"].shape[1]:]:
            text = tok.decode(row, skip_special_tokens=True)
            replies.append(text.replace("<think>", "").replace("</think>", "").strip())
    return replies


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--test-file", default="")
    ap.add_argument("--qlora", action="store_true", help="load the base in 4-bit, as it was trained")
    args = ap.parse_args()

    prompts = list(TEST_PROMPTS)
    if args.test_file and os.path.exists(args.test_file):
        prompts += [json.loads(line)["prompt"] for line in open(args.test_file)]

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype) if args.qlora else None
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, quantization_config=quant, device_map={"": 0})
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()

    start = time.time()
    with model.disable_adapter():
        base_prompted = generate(tok, model, prompts, SYSTEM)
        base_plain = generate(tok, model, prompts, None)
    tuned = generate(tok, model, prompts, None)
    minutes = (time.time() - start) / 60
    answers = {"base_prompted": base_prompted, "base_plain": base_plain, "tuned": tuned}

    lines = [f"# Eval: {args.tag}", "",
             f"Model `{args.model}`, adapter `{args.adapter}`. {len(prompts)} test prompts, greedy decoding, "
             f"{minutes:.1f} min.", "",
             "Rule check (`src/rule_check.py`): pass rate = archaic enough and no flagged problem.", "",
             "| Answers | Pass rate | Archaic words per 100 | With grammar errors | Stock opener | Good sir | Overdone |",
             "|---|---|---|---|---|---|---|"]
    scores = {}
    for name, texts in answers.items():
        s = summary([check(t) for t in texts])
        scores[name] = s
        lines.append(f"| {name} | {s['pass_rate']} | {s['mean_archaic_per_100']} | {s['with_errors']} | "
                     f"{s['stock_opener']} | {s['good_sir']} | {s['overdone']} |")
    lines += ["", "| Prompt | base_prompted | base_plain | tuned |", "|---|---|---|---|"]
    for i, p in enumerate(prompts):
        lines.append(f"| {cell(p)} | {cell(base_prompted[i])} | {cell(base_plain[i])} | {cell(tuned[i])} |")
    open(f"notes/eval_{args.tag}.md", "w").write("\n".join(lines) + "\n")

    rng = random.Random(42)
    key, ab = [], ["# Blind A/B: " + args.tag, "",
                   "For each prompt, pick the better answer (A or B): archaic style, correct grammar, and a correct, "
                   "helpful answer. Write the pick and a short reason in the last column. "
                   f"Then check against `data/ab_{args.tag}_key.json`.", "",
                   "| # | Prompt | A | B | Pick and reason |", "|---|---|---|---|---|"]
    for i, p in enumerate(prompts):
        tuned_is_a = rng.random() < 0.5
        a, b = (tuned[i], base_prompted[i]) if tuned_is_a else (base_prompted[i], tuned[i])
        key.append({"n": i + 1, "A": "tuned" if tuned_is_a else "base_prompted",
                    "B": "base_prompted" if tuned_is_a else "tuned"})
        ab.append(f"| {i + 1} | {cell(p)} | {cell(a)} | {cell(b)} | |")
    open(f"notes/ab_{args.tag}.md", "w").write("\n".join(ab) + "\n")
    os.makedirs("data", exist_ok=True)
    json.dump(key, open(f"data/ab_{args.tag}_key.json", "w"), indent=1)
    json.dump(scores, open(os.path.join(args.adapter, "eval_scores.json"), "w"), indent=1)
    # answers for the model judges on Kaggle (src/kaggle_judge.py)
    os.makedirs("judge/inputs", exist_ok=True)
    with open(f"judge/inputs/eval_{args.tag}.jsonl", "w") as f:
        for name in ("base_prompted", "tuned"):
            for i, p in enumerate(prompts):
                f.write(json.dumps({"id": f"{args.tag}/{name}/{i}", "source": f"{args.tag}/{name}",
                                    "prompt": p, "answer": answers[name][i]}) + "\n")
    print(json.dumps(scores, indent=1))
    print(f"wrote notes/eval_{args.tag}.md, notes/ab_{args.tag}.md in {minutes:.1f} min")


if __name__ == "__main__":
    main()
