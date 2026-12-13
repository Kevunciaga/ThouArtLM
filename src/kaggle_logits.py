"""Save the Qwen3.5-9B teacher's word probabilities on our archaic answers, for logit distillation (Kaggle GPU).

In a Kaggle notebook (Accelerator: GPU T4, Internet: on):

    !git clone https://github.com/Kevunciaga/ThouArtLM.git
    %cd ThouArtLM
    !pip install -q transformers==5.27.1 accelerate bitsandbytes
    !python src/kaggle_logits.py

Output: /kaggle/working/teacher_logits.pt (download it into data/).

For every answer in distill/pairs.jsonl, the teacher reads it word by word and, at each position, writes down
its top 20 next-word candidates with their log-probabilities. The teacher sees the full archaic prompt
(rules + 3 examples), the student will later see only the bare question. The answer tokens are the same for both,
so the student learns "how the prompted 9B would weigh each word here" without needing the prompt.
Qwen3.5-9B and Qwen3.5-2B share one tokenizer, so token ids match.
"""

import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, os.path.dirname(__file__))
from teacher_test import TEACHER, build_messages  # noqa: E402

TEACHER = os.environ.get("TEACHER", TEACHER)  # override for a local dry run with a small model
OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "out"
PAIRS = os.path.join(os.path.dirname(__file__), "..", "distill", "pairs.jsonl")
TOP_K = 20


def answer_ids(tok, answer):
    # tokenized on its own, so teacher and student get exactly the same answer tokens
    return tok(answer + "<|im_end|>", add_special_tokens=False)["input_ids"]


def prefix_ids(tok, messages):
    text = tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False, tokenize=False)
    return tok(text, add_special_tokens=False)["input_ids"]


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = [json.loads(line) for line in open(PAIRS)]
    rows = rows[:limit] if limit else rows

    tok = AutoTokenizer.from_pretrained(TEACHER)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(TEACHER, quantization_config=quant, device_map="auto")
    model.eval()
    print(f"loaded {TEACHER}, {len(rows)} answers", flush=True)

    out, start = [], time.time()
    for i, r in enumerate(rows):
        prefix = prefix_ids(tok, build_messages(r["prompt"], few_shot=True))  # teacher: rules + 3 examples
        ans = answer_ids(tok, r["answer"])
        ids = torch.tensor([prefix + ans], device=model.device)
        with torch.no_grad():
            logits = model(input_ids=ids, logits_to_keep=len(ans) + 1).logits[0, :-1].float()  # predicts each answer token
        logprobs = torch.log_softmax(logits, dim=-1)
        top = logprobs.topk(TOP_K, dim=-1)
        out.append({
            "prompt": r["prompt"],
            "answer_ids": torch.tensor(ans, dtype=torch.int32),
            "top_ids": top.indices.to(torch.int32).cpu(),
            "top_logprobs": top.values.to(torch.float16).cpu(),
        })
        if (i + 1) % 25 == 0 or i + 1 == len(rows):
            rate = (i + 1) / (time.time() - start) * 60
            print(f"{i + 1}/{len(rows)}, {rate:.0f} per minute", flush=True)
            torch.save({"teacher": TEACHER, "top_k": TOP_K, "rows": out}, os.path.join(OUT_DIR, "teacher_logits.pt"))
    print(f"wrote {os.path.join(OUT_DIR, 'teacher_logits.pt')}")


if __name__ == "__main__":
    main()
