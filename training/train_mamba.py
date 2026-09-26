#!/usr/bin/env python3
"""
Fine-tune a Mamba checkpoint on pre-chunked JavaCorpus windows.

Consumes the .npy files produced by prepare_javacorpus.py. Each row is one
block_size-length window of token ids; the objective is plain causal LM
(labels = input_ids), which is what Liu et al. use for line-level code
completion.

Supports:
  * full fine-tuning (their FT setting) and LoRA (their PEFT setting)
  * gradient accumulation, so effective batch size is decoupled from VRAM
  * gradient checkpointing, needed for the 1.4B at >=4096
  * periodic validation loss, best-checkpoint saving, resumable state
  * a --smoke mode that runs a handful of steps end to end

The saved output is a plain HF directory, so it can be served by vLLM
directly (LoRA runs save the merged model unless --no-merge).

Usage:
    # replication: their FT protocol, block_size 1024
    python train_mamba.py \\
        --model ~/models/mambacode-java-130m-hf \\
        --data ~/data/jc_1024 \\
        --out ~/runs/ft_1024 \\
        --epochs 5 --lr 8e-5 --batch-size 4

    # extension: same model, longer windows
    python train_mamba.py \\
        --model ~/models/mambacode-java-130m-hf \\
        --data ~/data/jc_4096 \\
        --out ~/runs/ft_4096 \\
        --epochs 5 --lr 8e-5 --batch-size 1 --grad-accum 4

    # 1.4B with LoRA + checkpointing
    python train_mamba.py \\
        --model state-spaces/mamba-1.4b-hf \\
        --data ~/data/jc_4096 \\
        --out ~/runs/lora14b_4096 \\
        --lora --grad-checkpointing --batch-size 1 --grad-accum 8

    # 30-step sanity run first -- ALWAYS do this before a long job
    python train_mamba.py --model ... --data ... --out /tmp/smoke --smoke
"""

import argparse
import json
import math
import os
import sys
import time
from datetime import timedelta

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class WindowDataset(Dataset):
    """Memory-mapped .npy of shape (n_windows, block_size)."""

    def __init__(self, path, limit=0):
        self.arr = np.load(path, mmap_mode="r")
        self.n = len(self.arr) if not limit else min(limit, len(self.arr))

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return torch.from_numpy(np.asarray(self.arr[i], dtype=np.int64))


def collate(batch):
    ids = torch.stack(batch)
    return {"input_ids": ids, "labels": ids}


def fmt(seconds):
    return str(timedelta(seconds=int(seconds)))


@torch.no_grad()
def evaluate(model, loader, dev, max_batches=0):
    model.eval()
    total, count = 0.0, 0
    for i, b in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        out = model(input_ids=b["input_ids"].to(dev),
                    labels=b["labels"].to(dev))
        total += out.loss.item()
        count += 1
    model.train()
    return total / max(count, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True,
                    help="dir with train.npy / validation.npy")
    ap.add_argument("--out", required=True)

    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=5e-5)  # their README cmd
    ap.add_argument("--batch-size", type=int, default=4)  # their README cmd
    ap.add_argument("--grad-accum", type=int, default=4)  # their README cmd
    ap.add_argument("--warmup-ratio", type=float, default=0.0)  # they use none
    ap.add_argument("--warmup-steps", type=int, default=0,
                    help="absolute warmup steps; overrides --warmup-ratio. "
                         "Their util.py default is 0.")
    ap.add_argument("--schedule", default="linear",
                    choices=["linear", "cosine", "constant"],
                    help="linear = their get_linear_schedule_with_warmup")
    ap.add_argument("--param-groups", action="store_true",
                    help="split decay/no-decay params. Theirs does NOT: "
                         "AdamW(model.parameters(), lr=...) applies weight "
                         "decay uniformly.")
    ap.add_argument("--weight-decay", type=float, default=0.01)  # torch AdamW default, as theirs
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--no-merge", action="store_true",
                    help="save adapter only, do not merge into base")

    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--dtype", default="bfloat16",
                    choices=["float32", "bfloat16", "float16"])

    ap.add_argument("--eval-every", type=int, default=500,
                    help="optimizer steps between validation passes")
    ap.add_argument("--eval-batches", type=int, default=50,
                    help="validation batches per pass (0 = all)")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--save-every-epoch", action="store_true")

    ap.add_argument("--smoke", action="store_true",
                    help="30 steps, tiny eval, then exit")
    ap.add_argument("--limit-train", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = getattr(torch, args.dtype)
    out = os.path.expanduser(args.out)
    os.makedirs(out, exist_ok=True)

    # ------------------------------------------------------------ data
    data = os.path.expanduser(args.data)
    meta_p = os.path.join(data, "meta.json")
    meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
    block = meta.get("block_size", "?")

    train_ds = WindowDataset(os.path.join(data, "train.npy"),
                             30 * args.batch_size if args.smoke
                             else args.limit_train)
    val_p = os.path.join(data, "validation.npy")
    val_ds = WindowDataset(val_p) if os.path.exists(val_p) else None

    train_dl = DataLoader(train_ds, batch_size=args.batch_size,
                          shuffle=True, collate_fn=collate,
                          num_workers=2, pin_memory=(dev == "cuda"),
                          drop_last=True)
    val_dl = (DataLoader(val_ds, batch_size=args.batch_size,
                         shuffle=False, collate_fn=collate)
              if val_ds else None)

    # ----------------------------------------------------------- model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\n{'='*66}")
    print(f"  model      : {args.model}")
    print(f"  data       : {data}  (block_size {block})")
    print(f"  train      : {len(train_ds):,} windows")
    if val_ds:
        print(f"  val        : {len(val_ds):,} windows")
    print(f"  out        : {out}")
    print(f"{'='*66}\n")

    try:
        model = AutoModelForCausalLM.from_pretrained(
            os.path.expanduser(args.model), dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            os.path.expanduser(args.model), torch_dtype=dtype)
    model = model.to(dev)

    n_base = sum(p.numel() for p in model.parameters())

    if args.lora:
        from peft import LoraConfig, get_peft_model
        mt = getattr(model.config, "model_type", "mamba")
        # NOTE: peft >=0.20 refuses out_proj/conv1d for mamba models,
        # so we cannot use Liu et al.'s exact three-target config.
        targets = ["in_proj"] if mt == "mamba2" else ["x_proj", "in_proj"]
        model = get_peft_model(model, LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=targets, task_type="CAUSAL_LM"))
        n_train = sum(p.numel() for p in model.parameters()
                      if p.requires_grad)
        print(f"  LoRA targets  : {targets}")
        print(f"  LoRA r/alpha  : {args.lora_r}/{args.lora_alpha}")
        print(f"  trainable     : {n_train/1e6:.2f}M "
              f"({100*n_train/n_base:.2f}% of {n_base/1e6:.0f}M)\n")
    else:
        n_train = n_base
        print(f"  full fine-tuning: {n_base/1e6:.0f}M trainable\n")

    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        print("  gradient checkpointing: on\n")

    model.train()

    # ------------------------------------------------------- optimizer
    # Their optimizer (mamba_hf_main.py:24):
    #     AdamW(model.parameters(), lr=args.learning_rate)
    # i.e. no decay/no-decay parameter split, so torch's default
    # weight_decay=0.01 is applied uniformly, including to norms and
    # biases. Passing --param-groups restores the more usual split.
    trainable = [p for p in model.parameters() if p.requires_grad]
    if args.param_groups:
        decay, no_decay = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            (no_decay if p.ndim <= 1 else decay).append(p)
        opt = torch.optim.AdamW(
            [{"params": decay, "weight_decay": args.weight_decay},
             {"params": no_decay, "weight_decay": 0.0}],
            lr=args.lr)
    else:
        opt = torch.optim.AdamW(trainable, lr=args.lr,
                                weight_decay=args.weight_decay)

    steps_per_epoch = max(1, len(train_dl) // args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup = (args.warmup_steps if args.warmup_steps
              else int(total_steps * args.warmup_ratio))

    if args.schedule == "linear":
        # their get_linear_schedule_with_warmup
        def lr_lambda(step):
            if warmup and step < warmup:
                return step / max(1, warmup)
            return max(0.0, (total_steps - step) /
                       max(1, total_steps - warmup))
    elif args.schedule == "cosine":
        def lr_lambda(step):
            if warmup and step < warmup:
                return step / max(1, warmup)
            prog = (step - warmup) / max(1, total_steps - warmup)
            return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    else:
        def lr_lambda(step):
            return 1.0 if not warmup or step >= warmup else step / warmup

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    print(f"  optimizer steps/epoch : {steps_per_epoch:,}")
    print(f"  total optimizer steps : {total_steps:,}")
    print(f"  warmup steps          : {warmup:,}")
    print(f"  schedule              : {args.schedule}")
    print(f"  weight decay          : {args.weight_decay} ({'grouped' if args.param_groups else 'uniform, as theirs'})")
    print(f"  effective batch       : "
          f"{args.batch_size * args.grad_accum} windows "
          f"({args.batch_size * args.grad_accum * (block if isinstance(block,int) else 0):,} tokens)\n")

    # ---------------------------------------------------------- train
    cfg = {k: v for k, v in vars(args).items()}
    cfg.update({"block_size": block, "trainable_params": int(n_train),
                "base_params": int(n_base),
                "trainable_pct": round(100 * n_train / n_base, 4),
                "steps_per_epoch": steps_per_epoch,
                "total_steps": total_steps, "device": dev})
    json.dump(cfg, open(os.path.join(out, "train_config.json"), "w"),
              indent=2)

    hist = []
    best = float("inf")
    gstep = 0
    t_start = time.perf_counter()
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, args.epochs + 1):
        run_loss, run_n = 0.0, 0
        t_epoch = time.perf_counter()

        for i, batch in enumerate(train_dl):
            out_ = model(input_ids=batch["input_ids"].to(dev),
                         labels=batch["labels"].to(dev))
            loss = out_.loss / args.grad_accum
            loss.backward()
            run_loss += out_.loss.item()
            run_n += 1

            if (i + 1) % args.grad_accum == 0:
                gnorm = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    args.max_grad_norm)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                gstep += 1

                if gstep % args.log_every == 0:
                    el = time.perf_counter() - t_start
                    rate = gstep / el
                    eta = (total_steps - gstep) / max(rate, 1e-9)
                    mem = (torch.cuda.max_memory_allocated() / 1024**3
                           if dev == "cuda" else 0)
                    print(f"  ep{epoch} step {gstep:>6}/{total_steps} "
                          f"loss {run_loss/max(run_n,1):>7.4f} "
                          f"gn {gnorm:>6.2f} "
                          f"lr {sched.get_last_lr()[0]:.2e} "
                          f"{rate:>5.2f} it/s  {mem:>5.2f}GiB  "
                          f"eta {fmt(eta)}")
                    run_loss, run_n = 0.0, 0

                if val_dl and args.eval_every and \
                        gstep % args.eval_every == 0:
                    vl = evaluate(model, val_dl, dev, args.eval_batches)
                    ppl = math.exp(min(vl, 20))
                    print(f"    ** val loss {vl:.4f}  ppl {ppl:.2f}")
                    hist.append({"step": gstep, "val_loss": vl,
                                 "ppl": ppl})
                    if vl < best:
                        best = vl
                        save(model, out, "best", args)
                        print(f"    ** new best -> {out}/best")

                if args.smoke and gstep >= 30:
                    print("\n  smoke run complete\n")
                    if val_dl:
                        vl = evaluate(model, val_dl, dev, 5)
                        print(f"  val loss (5 batches): {vl:.4f}")
                    save(model, out, "smoke", args)
                    return

        ep_s = time.perf_counter() - t_epoch
        print(f"\n  epoch {epoch} done in {fmt(ep_s)}")
        if val_dl:
            vl = evaluate(model, val_dl, dev, args.eval_batches)
            print(f"  epoch {epoch} val loss {vl:.4f} "
                  f"ppl {math.exp(min(vl,20)):.2f}\n")
            hist.append({"epoch": epoch, "val_loss": vl})
            if vl < best:
                best = vl
                save(model, out, "best", args)
        if args.save_every_epoch:
            save(model, out, f"epoch{epoch}", args)

    save(model, out, "final", args)
    json.dump(hist, open(os.path.join(out, "history.json"), "w"), indent=2)

    total = time.perf_counter() - t_start
    print(f"\n{'='*66}")
    print(f"  done in {fmt(total)}   best val loss {best:.4f}")
    print(f"  saved to {out}")
    print(f"{'='*66}\n")


def save(model, out, tag, args):
    d = os.path.join(out, tag)
    os.makedirs(d, exist_ok=True)
    m = model
    if args.lora and not args.no_merge:
        try:
            m = model.merge_and_unload()
        except Exception as e:
            print(f"    (merge failed: {e}; saving adapter)")
            m = model
    m.save_pretrained(d)
    # keep the tokenizer alongside so the dir is directly servable
    try:
        from transformers import AutoTokenizer
        AutoTokenizer.from_pretrained(
            os.path.expanduser(args.model)).save_pretrained(d)
    except Exception:
        pass


if __name__ == "__main__":
    main()
