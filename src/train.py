"""SFT with LoRA (or QLoRA) on teacher answers. Runs on Kaggle (T4/P100) or the laptop.

    python src/train.py --data data/train.jsonl --model LiquidAI/LFM3-1.7B --out runs/lfm3_lora
    python src/train.py --data data/train.jsonl --model Qwen/Qwen3.5-2B --out runs/qwen_lora
    python src/train.py ... --qlora                 # 4-bit base model (QLoRA)
    python src/train.py ... --max-steps 20          # quick smoke test

The student sees only the question, with no system prompt, and learns to answer in archaic English anyway.
Loss is on the answer only (prompt-completion format). Answers that fail the rule check are dropped first.
Saves the LoRA adapter, the settings and the loss curve to --out.
"""

import argparse
import json
import os
import sys
import time

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

sys.path.insert(0, os.path.dirname(__file__))
from baseline import PROMPTS as TEST_PROMPTS  # noqa: E402
from rule_check import check, passes  # noqa: E402


def load_pairs(path, use_filter, limit):
    rows = [json.loads(line) for line in open(path)]
    test = {p.lower() for p in TEST_PROMPTS}
    rows = [r for r in rows if r["prompt"].lower() not in test]
    kept = [r for r in rows if passes(check(r["answer"]))] if use_filter else rows
    print(f"{len(rows)} pairs, {len(kept)} kept after rule check" if use_filter else f"{len(rows)} pairs, no filter")
    return kept[:limit] if limit else kept


def to_dataset(rows):
    return Dataset.from_list([
        {
            "prompt": [{"role": "user", "content": r["prompt"]}],
            "completion": [{"role": "assistant", "content": r["answer"]}],
            "chat_template_kwargs": {"enable_thinking": False},
        }
        for r in rows
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="LiquidAI/LFM3-1.7B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N pairs")
    ap.add_argument("--no-filter", action="store_true")
    args = ap.parse_args()

    rows = load_pairs(args.data, not args.no_filter, args.limit)
    dataset = to_dataset(rows)
    bf16 = torch.cuda.is_bf16_supported()  # T4 and P100: no, so fp16
    dtype = torch.bfloat16 if bf16 else torch.float16

    tok = AutoTokenizer.from_pretrained(args.model)
    quant = None
    if args.qlora:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
    # native transformers code, never trust_remote_code (LFM3 remote code breaks generation, notes/log.md)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, quantization_config=quant, device_map={"": 0}
    )
    lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                      target_modules="all-linear", task_type="CAUSAL_LM")
    config = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,  # a float below 1 is a fraction of all steps
        max_length=args.max_length,
        bf16=bf16,
        fp16=not bf16,
        gradient_checkpointing=True,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        seed=42,
    )
    trainer = SFTTrainer(model=model, args=config, train_dataset=dataset, processing_class=tok, peft_config=lora)
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in trainer.model.parameters())
    print(f"trainable {trainable / 1e6:.1f}M of {total / 1e9:.2f}B parameters ({100 * trainable / total:.2f}%)")

    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    trainer.train()
    minutes = (time.time() - start) / 60
    trainer.save_model(args.out)

    losses = [{"step": h["step"], "loss": h["loss"]} for h in trainer.state.log_history if "loss" in h]
    info = {
        **vars(args), "pairs": len(rows), "trainable_params": trainable, "minutes": round(minutes, 1),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "dtype": str(dtype),
        "first_loss": losses[0]["loss"] if losses else None, "last_loss": losses[-1]["loss"] if losses else None,
        "losses": losses,
    }
    json.dump(info, open(os.path.join(args.out, "run_info.json"), "w"), indent=1)
    print(f"done in {minutes:.1f} min, peak GPU {info['peak_gpu_gb']} GB, "
          f"loss {info['first_loss']} -> {info['last_loss']}, adapter in {args.out}")


if __name__ == "__main__":
    main()
