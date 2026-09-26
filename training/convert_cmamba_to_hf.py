#!/usr/bin/env python3
"""
Convert ASE-CMamba (Liu et al., ASE 2025) training checkpoints into
HF-format model directories that vLLM can serve.

Source format:  torch checkpoint dict with keys
                {model_state_dict, optimizer_state_dict, scheduler}
                tensors named  model.backbone.*  /  model.lm_head.weight
                (raw mamba_ssm MambaLMHeadModel wrapped by their trainer)

Target format:  HF MambaForCausalLM directory
                tensors named  backbone.*  /  lm_head.weight
                + config.json  + tokenizer files

Handles BOTH Mamba-1 (MambaForCausalLM) and Mamba-2 (Mamba2ForCausalLM).
The architecture is auto-detected from the tensor names.

The same two renames apply to both:
  1. strip leading "model."           (their trainer wrapper prefix)
  2. backbone.embedding -> embeddings (HF uses the plural)
All other key names already match HF exactly.

Usage:
  python convert_cmamba_to_hf.py \
      --src  ~/models/CMamba-v3/pretrained_mamba/Mamba/java/130m/model.bin \
      --dst  ~/models/mambacode-java-130m-hf \
      --tokenizer-from ~/.cache/huggingface/hub/models--state-spaces--mamba-1.4b-hf

  # convert all four at once:
  python convert_cmamba_to_hf.py --all \
      --root ~/models/CMamba-v3/pretrained_mamba \
      --outdir ~/models/cmamba-hf \
      --tokenizer-from ~/.cache/huggingface/hub/models--state-spaces--mamba-1.4b-hf
"""

import argparse
import glob
import json
import os
import shutil
import sys

import torch

TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
]


def remap_key(k: str) -> str:
    """Apply the two renames needed to go from their format to HF format."""
    if k.startswith("model."):
        k = k[len("model.") :]
    # HF MambaForCausalLM uses backbone.embeddings.weight (plural)
    if k.startswith("backbone.embedding."):
        k = k.replace("backbone.embedding.", "backbone.embeddings.", 1)
    return k


def load_state_dict(src: str) -> dict:
    obj = torch.load(src, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "model_state_dict" in obj:
        sd = obj["model_state_dict"]
        print(f"  found training checkpoint; discarding "
              f"{sorted(set(obj) - {'model_state_dict'})}")
    else:
        sd = obj
    return sd


def detect_arch(sd: dict) -> str:
    """Mamba-1 has x_proj/dt_proj; Mamba-2 has dt_bias and an in-mixer norm."""
    if any(".mixer.x_proj.weight" in k for k in sd):
        return "mamba"
    if any(".mixer.dt_bias" in k for k in sd):
        return "mamba2"
    raise ValueError("cannot tell Mamba-1 from Mamba-2 from these keys")


def infer_config_mamba2(sd: dict) -> dict:
    """Derive HF Mamba2Config fields from tensor shapes."""
    vocab_size, d_model = sd["backbone.embeddings.weight"].shape
    n_layer = 1 + max(
        int(k.split(".")[2]) for k in sd if k.startswith("backbone.layers.")
    )
    num_heads = sd["backbone.layers.0.mixer.A_log"].shape[0]
    d_inner = sd["backbone.layers.0.mixer.out_proj.weight"].shape[1]
    head_dim = d_inner // num_heads
    conv_dim = sd["backbone.layers.0.mixer.conv1d.weight"].shape[0]
    d_conv = sd["backbone.layers.0.mixer.conv1d.weight"].shape[-1]
    # conv_dim = d_inner + 2 * n_groups * d_state
    groups_times_state = (conv_dim - d_inner) // 2
    # n_groups is almost always 1 in these checkpoints; d_state follows
    n_groups = 1
    d_state = groups_times_state // n_groups

    use_bias = "backbone.layers.0.mixer.out_proj.bias" in sd
    use_conv_bias = "backbone.layers.0.mixer.conv1d.bias" in sd
    tie = (
        torch.equal(sd["backbone.embeddings.weight"], sd["lm_head.weight"])
        if "lm_head.weight" in sd
        else True
    )

    return {
        "architectures": ["Mamba2ForCausalLM"],
        "model_type": "mamba2",
        "vocab_size": int(vocab_size),
        "hidden_size": int(d_model),
        "num_heads": int(num_heads),
        "head_dim": int(head_dim),
        "state_size": int(d_state),
        "n_groups": int(n_groups),
        "conv_kernel": int(d_conv),
        "num_hidden_layers": int(n_layer),
        "expand": int(d_inner // d_model),
        "chunk_size": 256,
        "use_bias": bool(use_bias),
        "use_conv_bias": bool(use_conv_bias),
        "hidden_act": "silu",
        "residual_in_fp32": True,
        "rms_norm": True,
        "layer_norm_epsilon": 1e-5,
        "norm_before_gate": False,
        "time_step_rank": "auto",
        "time_step_min": 0.001,
        "time_step_max": 0.1,
        "time_step_floor": 1e-4,
        "time_step_limit": [0.0, float("inf")],
        "rescale_prenorm_residual": False,
        "use_cache": True,
        "initializer_range": 0.1,
        "tie_word_embeddings": bool(tie),
        "bos_token_id": 0,
        "eos_token_id": 0,
        "pad_token_id": 0,
        "torch_dtype": "float32",
    }


def infer_config(sd: dict) -> dict:
    """Derive HF MambaConfig (Mamba-1) fields from tensor shapes."""
    vocab_size, d_model = sd["backbone.embeddings.weight"].shape
    n_layer = 1 + max(
        int(k.split(".")[2])
        for k in sd
        if k.startswith("backbone.layers.")
    )
    d_inner = sd["backbone.layers.0.mixer.conv1d.weight"].shape[0]
    d_conv = sd["backbone.layers.0.mixer.conv1d.weight"].shape[-1]
    d_state = sd["backbone.layers.0.mixer.A_log"].shape[1]
    dt_rank = sd["backbone.layers.0.mixer.dt_proj.weight"].shape[1]
    use_bias = "backbone.layers.0.mixer.out_proj.bias" in sd
    use_conv_bias = "backbone.layers.0.mixer.conv1d.bias" in sd
    tie = torch.equal(
        sd["backbone.embeddings.weight"], sd["lm_head.weight"]
    ) if "lm_head.weight" in sd else True

    return {
        "architectures": ["MambaForCausalLM"],
        "model_type": "mamba",
        "vocab_size": int(vocab_size),
        "hidden_size": int(d_model),
        "intermediate_size": int(d_inner),
        "state_size": int(d_state),
        "conv_kernel": int(d_conv),
        "num_hidden_layers": int(n_layer),
        "time_step_rank": int(dt_rank),
        "expand": int(d_inner // d_model),
        "use_bias": bool(use_bias),
        "use_conv_bias": bool(use_conv_bias),
        "hidden_act": "silu",
        "residual_in_fp32": True,
        "rms_norm": True,
        "layer_norm_epsilon": 1e-5,
        "time_step_scale": 1.0,
        "time_step_min": 0.001,
        "time_step_max": 0.1,
        "time_step_init_scheme": "random",
        "time_step_floor": 1e-4,
        "rescale_prenorm_residual": False,
        "use_cache": True,
        "initializer_range": 0.1,
        "tie_word_embeddings": bool(tie),
        "bos_token_id": 0,
        "eos_token_id": 0,
        "pad_token_id": 0,
        "torch_dtype": "float32",
    }


def copy_tokenizer(tok_src: str, dst: str) -> None:
    """Copy HF tokenizer files. tok_src may be an HF cache dir or a plain dir."""
    if not tok_src:
        print("  ! no --tokenizer-from given; you must add tokenizer files "
              "before serving")
        return

    tok_src = os.path.expanduser(tok_src)
    search_dirs = [tok_src]
    # handle an HF hub cache layout: <repo>/snapshots/<hash>/
    search_dirs += sorted(glob.glob(os.path.join(tok_src, "snapshots", "*")))

    copied = []
    for name in TOKENIZER_FILES:
        for d in search_dirs:
            cand = os.path.join(d, name)
            if os.path.exists(cand):
                shutil.copy2(os.path.realpath(cand), os.path.join(dst, name))
                copied.append(name)
                break
    if copied:
        print(f"  tokenizer files copied: {', '.join(copied)}")
    else:
        print(f"  ! no tokenizer files found under {tok_src}")


def convert_one(src: str, dst: str, tokenizer_from: str,
                dtype: str = "float32") -> None:
    src = os.path.expanduser(src)
    dst = os.path.expanduser(dst)
    print(f"\n=== {src}\n -> {dst}")

    if not os.path.exists(src):
        print("  ! source not found, skipping")
        return

    sd = load_state_dict(src)
    print(f"  {len(sd)} tensors in source")

    new_sd = {}
    renamed = 0
    for k, v in sd.items():
        nk = remap_key(k)
        if nk != k:
            renamed += 1
        new_sd[nk] = v.contiguous()
    print(f"  {renamed} keys renamed")

    required = ["backbone.embeddings.weight", "backbone.norm_f.weight"]
    missing = [k for k in required if k not in new_sd]
    if missing:
        print(f"  ! MISSING expected keys: {missing}")
        print("  ! first 5 converted keys:", list(new_sd)[:5])
        return

    if "lm_head.weight" not in new_sd:
        print("  lm_head.weight absent -> tying to embeddings")
        new_sd["lm_head.weight"] = new_sd["backbone.embeddings.weight"]

    arch = detect_arch(new_sd)
    cfg = infer_config_mamba2(new_sd) if arch == "mamba2" else infer_config(new_sd)
    print(f"  detected architecture: {cfg['architectures'][0]}")

    if dtype != "float32":
        target = {"bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
        new_sd = {k: v.to(target) for k, v in new_sd.items()}
        cfg["torch_dtype"] = dtype

    if arch == "mamba2":
        print(f"  config: {cfg['num_hidden_layers']}L "
              f"d_model={cfg['hidden_size']} heads={cfg['num_heads']} "
              f"head_dim={cfg['head_dim']} d_state={cfg['state_size']} "
              f"n_groups={cfg['n_groups']} vocab={cfg['vocab_size']} "
              f"tied={cfg['tie_word_embeddings']}")
    else:
        print(f"  config: {cfg['num_hidden_layers']}L "
              f"d_model={cfg['hidden_size']} d_inner={cfg['intermediate_size']} "
              f"d_state={cfg['state_size']} vocab={cfg['vocab_size']} "
              f"tied={cfg['tie_word_embeddings']}")

    os.makedirs(dst, exist_ok=True)

    try:
        from safetensors.torch import save_file
        # safetensors refuses duplicate storage; clone if weights are tied
        if cfg["tie_word_embeddings"]:
            new_sd["lm_head.weight"] = new_sd["lm_head.weight"].clone()
        save_file(new_sd, os.path.join(dst, "model.safetensors"),
                  metadata={"format": "pt"})
        print("  wrote model.safetensors")
    except ImportError:
        torch.save(new_sd, os.path.join(dst, "pytorch_model.bin"))
        print("  wrote pytorch_model.bin (safetensors unavailable)")

    with open(os.path.join(dst, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    with open(os.path.join(dst, "generation_config.json"), "w") as f:
        json.dump({"bos_token_id": 0, "eos_token_id": 0,
                   "pad_token_id": 0}, f, indent=2)
    print("  wrote config.json, generation_config.json")

    copy_tokenizer(tokenizer_from, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src")
    ap.add_argument("--dst")
    ap.add_argument("--all", action="store_true",
                    help="convert all four pretrained_mamba checkpoints")
    ap.add_argument("--root",
                    default="~/models/CMamba-v3/pretrained_mamba")
    ap.add_argument("--outdir", default="~/models/cmamba-hf")
    ap.add_argument("--tokenizer-from", default="")
    ap.add_argument("--dtype", default="float32",
                    choices=["float32", "bfloat16", "float16"])
    args = ap.parse_args()

    if args.all:
        root = os.path.expanduser(args.root)
        outdir = os.path.expanduser(args.outdir)
        found = 0
        # Both Mamba-1 and Mamba-2 are handled; arch is auto-detected.
        for arch in ["Mamba", "Mamba-2"]:
            for lang in ["java", "python"]:
                for size_dir in sorted(glob.glob(
                        os.path.join(root, arch, lang, "*"))):
                    size = os.path.basename(size_dir)
                    src = os.path.join(size_dir, "model.bin")
                    if not os.path.exists(src):
                        continue
                    found += 1
                    tag = f"{arch.lower().replace('-', '')}code-{lang}-{size}"
                    convert_one(src, os.path.join(outdir, tag),
                                args.tokenizer_from, args.dtype)
        if not found:
            print(f"no model.bin found under {root}")
    else:
        if not args.src or not args.dst:
            ap.error("give --src and --dst, or use --all")
        convert_one(args.src, args.dst, args.tokenizer_from, args.dtype)


if __name__ == "__main__":
    main()
