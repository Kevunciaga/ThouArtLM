"""Baseline: ask each base model to answer in archaic English, before any training.

Writes a side-by-side table to notes/baseline.md. These prompts are test prompts:
never put them in the training data.
"""

import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = ["LiquidAI/LFM3-1.7B", "Qwen/Qwen3.5-2B"]
SYSTEM = (
    "Always answer in archaic English, the Early Modern English of Shakespeare and the King James Bible: "
    "thou, thee, thy, hath, doth, art. Keep the answer correct and helpful."
)
PROMPTS = [
    "Hey, how are you doing today?",
    "What should I eat for breakfast?",
    "My friend is ignoring my messages. What should I do?",
    "Explain why the sky is blue.",
    "How do I boil an egg?",
    "Tell me a short story about a goat.",
    "Is it going to rain tomorrow?",
    "What is the best way to save money?",
    "Why do people need to sleep?",
    "Give me directions to the beach.",
]
OUT = "notes/baseline.md"


def answers(name):
    tok = AutoTokenizer.from_pretrained(name)
    # native transformers code, never trust_remote_code (see notes/log.md)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda")
    replies = []
    for prompt in PROMPTS:
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
        inputs = tok.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=False,
            return_tensors="pt", return_dict=True,
        ).to("cuda")
        out = model.generate(**inputs, max_new_tokens=150, do_sample=False, repetition_penalty=1.1)
        reply = tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        replies.append(reply.strip())
        print(f"[{name}] {prompt}\n{reply.strip()}\n", flush=True)
    del model
    torch.cuda.empty_cache()
    return replies


def cell(text):
    return text.replace("|", "\\|").replace("\n", "<br>")


if __name__ == "__main__":
    start = time.time()
    results = {name: answers(name) for name in MODELS}
    lines = [
        "# Baseline: base models told to answer in archaic English",
        "",
        f"System prompt: \"{SYSTEM}\". Greedy decoding, repetition_penalty 1.1, max 150 new tokens, thinking off.",
        "",
        "| Prompt | " + " | ".join(MODELS) + " |",
        "|---" * (len(MODELS) + 1) + "|",
    ]
    for i, prompt in enumerate(PROMPTS):
        lines.append(f"| {cell(prompt)} | " + " | ".join(cell(results[m][i]) for m in MODELS) + " |")
    open(OUT, "w").write("\n".join(lines) + "\n")
    print(f"wrote {OUT} in {time.time() - start:.0f} s", file=sys.stderr)
