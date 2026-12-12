"""Load each model and generate one reply, to check the setup works."""

import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = ["LiquidAI/LFM3-1.7B", "Qwen/Qwen3.5-2B"]
PROMPT = "Say hello and tell me one fact about Jamaica, in two sentences."


def run(name):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(
        # native transformers code, not trust_remote_code: LFM3's remote code
        # breaks the cache in transformers 5.27 and decodes garbage ("####")
        name, dtype=torch.bfloat16, device_map="cuda"
    )
    messages = [{"role": "user", "content": PROMPT}]
    inputs = tok.apply_chat_template(
        messages,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
        return_dict=True,
    ).to("cuda")
    start = time.time()
    out = model.generate(**inputs, max_new_tokens=120, do_sample=False)
    seconds = time.time() - start
    reply = tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    params = sum(p.numel() for p in model.parameters()) / 1e9
    memory = torch.cuda.max_memory_allocated() / 1e9
    print(f"== {name}: {params:.2f}B params, {memory:.1f} GB GPU, {seconds:.1f} s")
    print(reply.strip(), "\n")
    del model
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    for name in sys.argv[1:] or MODELS:
        run(name)
