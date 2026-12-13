"""Build DPO preference pairs from the SFT model's own answers, judged by the rule check.

    python src/dpo_pairs.py --adapter runs/qwen2b_from_9b --merged runs/qwen2b_sft_merged --n 300

1. Merge the SFT LoRA adapter into the base and save it (DPO starts from this, and uses it as the reference).
2. Take fresh Dolly prompts the SFT model never saw (not the 800 teacher prompts, not the test set).
3. Sample 4 answers per prompt, no system prompt, temperature 0.8.
4. Chosen = passing answer nearest 8 archaic words per 100, rejected = a broken or modern answer. Skip prompts where all pass or all fail.
"""

import argparse
import json
import os
import sys
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from kaggle_teacher import dolly_prompts  # noqa: E402
from rule_check import check, passes  # noqa: E402

BATCH = 8
SAMPLES = 4
MAX_NEW = 250
N_TEACHER = 800  # pool[:800] went to the 9B teacher for SFT data


def merge(base_name, adapter, out):
    if os.path.exists(os.path.join(out, "config.json")):
        print(f"merged model already in {out}")
        return
    base = AutoModelForCausalLM.from_pretrained(base_name, dtype=torch.bfloat16, device_map={"": 0})
    model = PeftModel.from_pretrained(base, adapter).merge_and_unload()  # W + B@A*scale folded into W
    model.save_pretrained(out)
    AutoTokenizer.from_pretrained(base_name).save_pretrained(out)
    print(f"merged {adapter} into {base_name}, saved to {out}")
    del model, base
    torch.cuda.empty_cache()


def sample(tok, model, prompts):
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                     enable_thinking=False, tokenize=False) for p in prompts]
    inputs = tok(texts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=True, temperature=0.8, top_p=0.95,
                             num_return_sequences=SAMPLES)
    new = out[:, inputs["input_ids"].shape[1]:]
    answers = []
    for row in new:
        finished = (row == tok.eos_token_id).any().item() or (row == tok.pad_token_id).any().item()
        answers.append((tok.decode(row, skip_special_tokens=True).strip(), finished))
    return [answers[i * SAMPLES:(i + 1) * SAMPLES] for i in range(len(prompts))]


TARGET = 8.0  # archaic words per 100 to aim for (9B teacher: about 9); "more" is not better


def pick(answers):
    scored = [(a, check(a)) for a, finished in answers if finished]  # drop cut-off answers
    good = [(a, r) for a, r in scored if passes(r)]
    bad = [(a, r) for a, r in scored if not passes(r)]
    if not good or not bad:
        return None
    # chosen: a passing answer at a natural density, not the most archaic one (v1 learned "more -eth wins")
    chosen = min(good, key=lambda x: abs(x[1]["archaic_per_100"] - TARGET))
    # rejected: a real mistake (fake form, bad grammar, caricature) if there is one, else the most modern
    broken = [(a, r) for a, r in bad if r["errors"] or r["overdone"] or r["opener"]]
    rejected = broken[0] if broken else min(bad, key=lambda x: x[1]["archaic_per_100"])
    return chosen[0], rejected[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--merged", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", default="data/dpo_pairs.jsonl")
    args = ap.parse_args()

    merge(args.base, args.adapter, args.merged)
    tok = AutoTokenizer.from_pretrained(args.merged)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.merged, dtype=torch.bfloat16, device_map={"": 0})

    _, pool = dolly_prompts()
    prompts = pool[N_TEACHER:N_TEACHER + args.n]
    kept, start = 0, time.time()
    samples = open(args.out.replace(".jsonl", "_samples.jsonl"), "w")  # every answer, to re-pick pairs later
    with open(args.out, "w") as f:
        for i in range(0, len(prompts), BATCH):
            batch = prompts[i:i + BATCH]
            for p, answers in zip(batch, sample(tok, model, batch)):
                samples.write(json.dumps({"prompt": p, "answers": answers}) + "\n")
                pair = pick(answers)
                if pair:
                    f.write(json.dumps({"prompt": p, "chosen": pair[0], "rejected": pair[1]}) + "\n")
                    kept += 1
            f.flush()
            done = i + len(batch)
            print(f"{done}/{len(prompts)} prompts, {kept} pairs, {(time.time() - start) / 60:.1f} min", flush=True)
    print(f"wrote {kept} pairs to {args.out}")


if __name__ == "__main__":
    main()
