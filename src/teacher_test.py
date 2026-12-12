"""Teacher test: Qwen3.5-9B in 4-bit answers the 10 test prompts with the teacher prompt.

Writes notes/teacher_test.md. Read it before generating any training data.
"""

import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from baseline import PROMPTS, cell

TEACHER = "Qwen/Qwen3.5-9B"
# same text as the teacher prompt in notes/style_guide.md
SYSTEM = (
    'Answer in archaic English, the Early Modern English of Shakespeare and the King James Bible. '
    'Address the reader as "thou" and "thee", and use the old verb forms correctly: thou art, thou hast, '
    'thou knowest; he hath, she doth, it maketh. Do not start with a greeting or an exclamation such as '
    '"Hark" or "Behold"; begin with the answer itself. Do not call the reader "good sir" or "good maid". '
    'Keep every fact correct and the answer as helpful and as long as a good modern answer would be. '
    'Do not overdo it: no "forsooth" or "verily" in every line.'
)
OUT = "notes/teacher_test.md"

# the 3 few-shot examples from notes/style_guide.md; prompt material only, never training or test data
FEW_SHOT = [
    ("What's a good way to fall asleep faster?",
     "Put away thy phone an hour ere thou liest down, for its light doth keep the mind awake. Keep thy chamber "
     "cool and dark, and rise at the same hour each morn, even upon the Sabbath. If sleep come not after twenty "
     "minutes, rise, read some dull book by dim light, and return when thine eyes grow heavy."),
    ("Why is the ocean salty?",
     "Rain falleth upon the land and weareth away the rocks, and the rivers carry their salts down unto the sea. "
     "The sun draweth up the water as vapour, but the salt it leaveth behind. Thus, over many ages, the sea hath "
     "grown salt, and salt it remaineth."),
    ("Give me three names for a pet cat.",
     "Here be three, and thou mayst choose: Whisker, for her fine moustache; Ember, if her coat be red as a dying "
     "fire; and Puck, should she prove a mischievous sprite."),
]


def build_messages(prompt, few_shot):
    messages = [{"role": "system", "content": SYSTEM}]
    if few_shot:
        for question, answer in FEW_SHOT:
            messages += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
    return messages + [{"role": "user", "content": prompt}]


def main(few_shot=False):
    out_path = OUT.replace(".md", "_fewshot.md") if few_shot else OUT
    mode = "few-shot (3 examples)" if few_shot else "zero-shot"
    tok = AutoTokenizer.from_pretrained(TEACHER)
    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
    )
    model = AutoModelForCausalLM.from_pretrained(TEACHER, quantization_config=quant, device_map="cuda")
    print(f"loaded, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB GPU", flush=True)
    rows = []
    start = time.time()
    for prompt in PROMPTS:
        messages = build_messages(prompt, few_shot)
        inputs = tok.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=False,
            return_tensors="pt", return_dict=True,
        ).to("cuda")
        out = model.generate(**inputs, max_new_tokens=250, do_sample=False, repetition_penalty=1.05)
        reply = tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        rows.append((prompt, reply))
        print(f"## {prompt}\n{reply}\n", flush=True)
    seconds = time.time() - start
    lines = [
        f"# Teacher test: {TEACHER}, 4-bit, {mode}",
        "",
        f"Teacher prompt from `notes/style_guide.md`. Greedy decoding, repetition_penalty 1.05, max 250 new tokens, "
        f"thinking off. {seconds:.0f} s for 10 prompts, peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB.",
        "",
        "| Prompt | Answer |",
        "|---|---|",
    ] + [f"| {cell(p)} | {cell(r)} |" for p, r in rows]
    open(out_path, "w").write("\n".join(lines) + "\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main(few_shot="--few-shot" in sys.argv)
