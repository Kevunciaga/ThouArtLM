"""Write the 200-prompt test set: data/eval_prompts.jsonl (190 Dolly prompts; src/eval.py adds the 10 hand-written).

    python src/make_eval.py
    python src/eval.py --model Qwen/Qwen3.5-2B --adapter runs/x --tag x --test-file data/eval_prompts.jsonl

The first 40 are the old held-out prompts (data/test_prompts.jsonl), so old and new results share them.
The other 150 come from the end of the shuffled Dolly pool, which src/kaggle_teacher.py now keeps out of the
training pool. The script checks that no prompt appears in any training file.
"""

import json
import os
import sys

from datasets import load_dataset

sys.path.insert(0, os.path.dirname(__file__))
from baseline import PROMPTS as HAND_WRITTEN  # noqa: E402
from kaggle_teacher import dolly_prompts, eval_prompts  # noqa: E402

OUT = "data/eval_prompts.jsonl"
TRAINING_FILES = [
    "data/train_9b_fewshot.jsonl", "data/selfdistill_qwen2b.jsonl", "data/dpo_pairs_v1.jsonl",
    "data/dpo_pairs_v2.jsonl", "data/dpo_pairs_v2_samples.jsonl", "distill/pairs.jsonl",
]


def main():
    prompts = eval_prompts()
    _, pool = dolly_prompts()
    used = set(pool)  # everything any generator may ever draw from
    for path in TRAINING_FILES:
        if os.path.exists(path):
            used |= {json.loads(line)["prompt"] for line in open(path)}
    leaked = [p for p in prompts if p in used]
    assert not leaked, f"{len(leaked)} test prompts also in training: {leaked[:3]}"
    assert len(set(prompts)) == len(prompts) == 190
    old = [json.loads(line)["prompt"] for line in open("data/test_prompts.jsonl")]
    assert prompts[:40] == old, "first 40 should be the old held-out prompts"

    category = {r["instruction"].strip(): r["category"] for r in load_dataset("databricks/databricks-dolly-15k", split="train")}
    with open(OUT, "w") as f:
        for p in prompts:
            f.write(json.dumps({"prompt": p, "category": category.get(p, "")}) + "\n")
    counts = {}
    for p in prompts:
        counts[category.get(p, "")] = counts.get(category.get(p, ""), 0) + 1
    print(f"wrote {OUT}: {len(prompts)} Dolly prompts + {len(HAND_WRITTEN)} hand-written = "
          f"{len(prompts) + len(HAND_WRITTEN)}; by category {counts}")


if __name__ == "__main__":
    main()
