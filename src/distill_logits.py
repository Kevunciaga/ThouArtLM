"""Logit distillation: train the 2B (LoRA) to match the 9B teacher's word probabilities.

    python src/distill_logits.py --out runs/qwen2b_logits                          # logits (KL to the teacher)
    python src/distill_logits.py --out runs/qwen2b_hard --kl-weight 0 --ce-weight 1  # plain SFT, same answers
    python src/distill_logits.py ... --max-steps 5 --limit 20                       # quick smoke test

Input is data/teacher_logits.pt from src/kaggle_logits.py: for each answer, the 9B's top 20 next-token
candidates and their log-probabilities at every answer position. The 9B saw the archaic system prompt and
3 examples; the student sees only the bare question, then the same answer tokens.

Loss at each answer position (the question tokens get no loss):
- kl: how far the student's probabilities are from the teacher's top 20 (renormalised to sum to 1).
  The student's log-probabilities are over the full vocabulary, so mass it puts outside the top 20 counts
  against it. 0 means the student weighs the top 20 exactly as the teacher does.
- ce: ordinary SFT loss, minus the log-probability of the actual answer token.
loss = kl_weight * kl + ce_weight * ce. Both are logged either way, so runs can be compared.

Running it twice, once with the default weights and once with --kl-weight 0 --ce-weight 1, gives logits vs
plain labels on exactly the same answers. Saves the LoRA adapter and run_info.json to --out, so
src/eval.py --adapter works unchanged.
"""

import argparse
import json
import math
import os
import random
import sys
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

sys.path.insert(0, os.path.dirname(__file__))
from baseline import PROMPTS as TEST_PROMPTS  # noqa: E402
from kaggle_logits import prefix_ids  # noqa: E402

LOGITS = "data/teacher_logits.pt"


def load_rows(path, limit):
    data = torch.load(path, weights_only=True)
    rows = data["rows"]
    test = {p.lower() for p in TEST_PROMPTS}
    if os.path.exists("data/test_prompts.jsonl"):
        test |= {json.loads(line)["prompt"].lower() for line in open("data/test_prompts.jsonl")}
    leaked = [r["prompt"] for r in rows if r["prompt"].lower() in test]
    assert not leaked, f"test prompts in the training data: {leaked[:3]}"
    for r in rows:
        assert len(r["answer_ids"]) == r["top_ids"].shape[0] == r["top_logprobs"].shape[0]
    print(f"{len(rows)} answers from {data['teacher']}, top {data['top_k']}")
    return (rows[:limit] if limit else rows), data["teacher"]


def build_example(tok, row):
    """Student input = bare question + the teacher's answer tokens. Position t predicts token t + 1."""
    prefix = prefix_ids(tok, [{"role": "user", "content": row["prompt"]}])
    answer = row["answer_ids"].long()
    ids = torch.tensor(prefix, dtype=torch.long)
    ids = torch.cat([ids, answer])
    n, k, p = len(ids), row["top_ids"].shape[1], len(prefix)
    top_ids = torch.zeros(n, k, dtype=torch.long)
    top_lp = torch.zeros(n, k)
    target = torch.zeros(n, dtype=torch.long)
    mask = torch.zeros(n, dtype=torch.bool)
    # logits at positions p-1 .. p+A-2 predict answer tokens 0 .. A-1, same as on the Kaggle side
    top_ids[p - 1:n - 1] = row["top_ids"].long()
    top_lp[p - 1:n - 1] = row["top_logprobs"].float()
    target[p - 1:n - 1] = answer
    mask[p - 1:n - 1] = True
    return {"input_ids": ids, "top_ids": top_ids, "top_lp": top_lp, "target": target, "mask": mask}


def collate(examples, pad_id):
    """Right padding: with causal attention, pads after the text cannot change the real positions."""
    n = max(len(e["input_ids"]) for e in examples)

    def pad(key, value):
        out = []
        for e in examples:
            x = e[key]
            fill = torch.full((n - len(x), *x.shape[1:]), value, dtype=x.dtype)
            out.append(torch.cat([x, fill]))
        return torch.stack(out)

    batch = {key: pad(key, 0) for key in ("top_ids", "top_lp", "target", "mask")}
    batch["input_ids"] = pad("input_ids", pad_id)
    batch["attention_mask"] = torch.stack(
        [(torch.arange(n) < len(e["input_ids"])).long() for e in examples])
    return batch


def distill_loss(logits, top_ids, top_lp, target, mask):
    """Per-position kl and ce, averaged over answer positions. logits: [B, T, V] from the student."""
    lse = logits.float().logsumexp(-1)                                    # [B, T], log of the softmax total
    student_top = logits.gather(-1, top_ids).float() - lse[..., None]     # student log-prob of the teacher's 20
    teacher = top_lp.float().softmax(-1)                                  # teacher top 20, renormalised
    kl = (teacher * (teacher.clamp_min(1e-9).log() - student_top)).sum(-1)
    ce = lse - logits.gather(-1, target[..., None]).squeeze(-1).float()
    return kl[mask].mean(), ce[mask].mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--data", default=LOGITS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kl-weight", type=float, default=1.0)
    ap.add_argument("--ce-weight", type=float, default=0.0)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N answers")
    args = ap.parse_args()

    rows, teacher = load_rows(args.data, args.limit)
    tok = AutoTokenizer.from_pretrained(args.model)
    examples = [build_example(tok, r) for r in rows]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    bf16 = torch.cuda.is_bf16_supported()  # T4 and P100: no, so fp16
    dtype = torch.bfloat16 if bf16 else torch.float16
    # native transformers code, never trust_remote_code (notes/log.md)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map={"": 0})
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                      target_modules="all-linear", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    steps_per_epoch = math.ceil(len(examples) / (args.batch * args.grad_accum))
    total_steps = args.max_steps if args.max_steps > 0 else math.ceil(steps_per_epoch * args.epochs)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.05 * total_steps), total_steps)
    # fp16 (T4) needs loss scaling so small gradients do not round to zero; bf16 does not
    scaler = torch.amp.GradScaler("cuda", enabled=not bf16)

    random.seed(42)
    torch.manual_seed(42)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    log, step, start = [], 0, time.time()
    print(f"{len(examples)} answers, {total_steps} steps, kl weight {args.kl_weight}, ce weight {args.ce_weight}")
    while step < total_steps:
        order = list(range(len(examples)))
        random.shuffle(order)
        batches = [order[i:i + args.batch] for i in range(0, len(order), args.batch)]
        for g in range(0, len(batches), args.grad_accum):
            group = batches[g:g + args.grad_accum]
            kl_sum = ce_sum = 0.0
            for idx in group:
                b = {k: v.to(model.device) for k, v in collate([examples[i] for i in idx], pad_id).items()}
                with torch.autocast("cuda", dtype=dtype):
                    logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
                kl, ce = distill_loss(logits, b["top_ids"], b["top_lp"], b["target"], b["mask"])
                loss = (args.kl_weight * kl + args.ce_weight * ce) / len(group)
                scaler.scale(loss).backward()
                kl_sum += kl.item() / len(group)
                ce_sum += ce.item() / len(group)
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            step += 1
            log.append({"step": step, "kl": round(kl_sum, 4), "ce": round(ce_sum, 4)})
            if step % 5 == 0 or step == 1:
                print(f"step {step}/{total_steps}  kl {kl_sum:.4f}  ce {ce_sum:.4f}  "
                      f"{(time.time() - start) / 60:.1f} min", flush=True)
            if step >= total_steps:
                break

    minutes = (time.time() - start) / 60
    model.save_pretrained(args.out)
    info = {
        **vars(args), "teacher": teacher, "answers": len(examples), "steps": total_steps,
        "minutes": round(minutes, 1), "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "dtype": str(dtype), "first": log[0], "last": log[-1], "log": log,
    }
    json.dump(info, open(os.path.join(args.out, "run_info.json"), "w"), indent=1)
    print(f"done in {minutes:.1f} min, peak GPU {info['peak_gpu_gb']} GB, "
          f"kl {log[0]['kl']} -> {log[-1]['kl']}, ce {log[0]['ce']} -> {log[-1]['ce']}, adapter in {args.out}")


if __name__ == "__main__":
    main()
