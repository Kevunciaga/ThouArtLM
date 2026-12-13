"""DPO with LoRA on top of the merged SFT model.

    python src/dpo.py --model runs/qwen2b_sft_merged --data data/dpo_pairs.jsonl --out runs/qwen2b_dpo

The model starts as the SFT model (LoRA merged in). A new LoRA adapter is trained on preference pairs.
With PEFT, the reference model is the same model with the new adapter switched off, so the reference is the SFT model.
Loss: DPO ("sigmoid") plus a small SFT term on the chosen answer, so the model does not drift from good answers.
Eval: python src/eval.py --model runs/qwen2b_sft_merged --adapter runs/qwen2b_dpo --tag qwen2b_dpo ...
(there "base" means the SFT model, so the eval compares DPO against SFT).
"""

import argparse
import json
import os
import time

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer


def to_dataset(path):
    rows = [json.loads(line) for line in open(path)]
    return Dataset.from_list([
        {
            "prompt": [{"role": "user", "content": r["prompt"]}],
            "chosen": [{"role": "assistant", "content": r["chosen"]}],
            "rejected": [{"role": "assistant", "content": r["rejected"]}],
            "chat_template_kwargs": {"enable_thinking": False},
        }
        for r in rows
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--sft-weight", type=float, default=0.2)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--max-steps", type=int, default=-1)
    args = ap.parse_args()

    dataset = to_dataset(args.data)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": 0})
    lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                      target_modules="all-linear", task_type="CAUSAL_LM")
    config = DPOConfig(
        output_dir=args.out,
        beta=args.beta,                       # how far the model may move from the reference
        loss_type=["sigmoid", "sft"],         # DPO loss + SFT loss on the chosen answer
        loss_weights=[1.0, args.sft_weight],
        learning_rate=args.lr,                # much lower than SFT's 2e-4
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        lr_scheduler_type="cosine",
        warmup_steps=0.1,
        max_length=640,
        bf16=True,
        gradient_checkpointing=True,
        precompute_ref_log_probs=True,        # reference scores computed once, before training
        logging_steps=2,
        save_strategy="no",
        report_to="none",
        seed=42,
    )
    trainer = DPOTrainer(model=model, args=config, train_dataset=dataset, processing_class=tok, peft_config=lora)

    first = trainer.train_dataset[0]
    print("PROMPT AS TRAINED:", repr(tok.decode(first["prompt_ids"])[-160:]))
    print("CHOSEN END:", repr(tok.decode(first["chosen_ids"])[-60:]))

    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    trainer.train()
    minutes = (time.time() - start) / 60
    trainer.save_model(args.out)

    keys = ["loss", "rewards/accuracies", "rewards/margins", "logps/chosen", "logps/rejected"]
    logs = [{k: h[k] for k in ["step"] + keys if k in h} for h in trainer.state.log_history if "loss" in h]
    info = {**vars(args), "pairs": len(dataset), "minutes": round(minutes, 1),
            "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "logs": logs}
    json.dump(info, open(os.path.join(args.out, "run_info.json"), "w"), indent=1)
    for row in logs:
        print(row)
    print(f"done in {minutes:.1f} min, peak GPU {info['peak_gpu_gb']} GB, adapter in {args.out}")


if __name__ == "__main__":
    main()
