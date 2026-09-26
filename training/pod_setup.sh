#!/usr/bin/env bash
# =====================================================================
#  MambaAgent — rented GPU pod setup
#
#  Paste and run. Everything lands on the network volume so a
#  terminated pod loses nothing.
#
#  Target: Ada (L40S, 4090) or Ampere (A100). NOT Blackwell — Phase 1
#  §5 records what that costs: FlashInfer arch-detection failures, no
#  tuned Mamba kernels, mamba-ssm compiled from source.
#
#  Usage:
#      bash pod_setup.sh            # full setup
#      bash pod_setup.sh --models   # re-download models only
# =====================================================================

set -euo pipefail

VOL="${VOL:-/workspace}"          # network volume mount point
MODELS="$VOL/models"
SCRIPTS="$VOL/scripts"
RESULTS="$VOL/results"

echo "=== MambaAgent pod setup ==="
nvidia-smi --query-gpu=name,memory.total,memory.free,compute_cap --format=csv
echo

# --- warn on Blackwell -----------------------------------------------
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
case "$CAP" in
  12.*|10.*)
    echo "!! compute capability $CAP is Blackwell."
    echo "!! Phase 1 §5: expect FlashInfer arch detection failures and"
    echo "!! source builds for mamba-ssm. Ada/Ampere strongly preferred."
    read -rp "   continue anyway? [y/N] " ok
    [[ "$ok" == "y" ]] || exit 1
    ;;
  *) echo "compute capability $CAP — good." ;;
esac

mkdir -p "$MODELS" "$SCRIPTS" "$RESULTS"

# --- environment ------------------------------------------------------
if [[ "${1:-}" != "--models" ]]; then
  echo
  echo "=== installing ==="
  pip install -q --upgrade pip
  pip install -q vllm rapidfuzz datasets sentence-transformers \
                 requests huggingface_hub fuzzywuzzy python-Levenshtein
  python -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__)"
fi

# --- models -----------------------------------------------------------
echo
echo "=== Codestral Mamba 7B (HF shards ONLY) ==="
# CRITICAL, Phase 1 §5 #2/#3: the repo ships BOTH Mistral and HF formats.
# Pulling consolidated.safetensors / params.json / tokenizer.model.v3
# makes vLLM read the HF config while loading Mistral keys, which fails
# with "no module or parameter named 'model'". The mistral format flags
# do not rescue it: Mamba2ForCausalLM has no Mistral->vLLM key mapper.
# --include is reliable; --exclude is not.
hf download mistralai/Mamba-Codestral-7B-v0.1 \
  --local-dir "$MODELS/codestral-mamba-7b" \
  --include "config.json" "generation_config.json" \
            "model-*.safetensors" "model.safetensors.index.json" \
            "tokenizer.json" "tokenizer_config.json" "special_tokens_map.json"

echo
echo "  verifying no Mistral-format files leaked in:"
for bad in consolidated.safetensors params.json tokenizer.model.v3; do
  if [[ -e "$MODELS/codestral-mamba-7b/$bad" ]]; then
    echo "  !! $bad present — DELETE IT before serving"
  fi
done
ls -la "$MODELS/codestral-mamba-7b"

echo
echo "=== Qwen2.5-Coder-7B-Instruct (baseline) ==="
hf download Qwen/Qwen2.5-Coder-7B-Instruct \
  --local-dir "$MODELS/qwen25-coder-7b-instruct"

# --- config sanity ----------------------------------------------------
echo
echo "=== Codestral config check ==="
python - <<'PY'
import json, os
p = os.path.join(os.environ.get("VOL", "/workspace"),
                 "models/codestral-mamba-7b/config.json")
c = json.load(open(p))
want = {"architectures": ["Mamba2ForCausalLM"], "num_hidden_layers": 64,
        "hidden_size": 4096, "state_size": 128, "num_heads": 128,
        "head_dim": 64, "n_groups": 8, "vocab_size": 32768}
for k, v in want.items():
    got = c.get(k)
    print(f"  {k:22} {got}  {'ok' if got == v else f'EXPECTED {v}'}")

conv_dim = c["hidden_size"] * c.get("expand", 2) + 2 * c["n_groups"] * c["state_size"]
s_conv = conv_dim * (c["conv_kernel"] - 1)
s_ssm  = c["num_heads"] * c["head_dim"] * c["state_size"]
print(f"\n  per-sequence state = {s_conv:,} conv + {s_ssm:,} ssm "
      f"= {s_conv + s_ssm:,} elements (~{(s_conv+s_ssm)*2/1e6:.1f} MB bf16)")
print("  constant in sequence length — this is the claim under test")
PY

echo
echo "=== setup done ==="
cat <<EOF

Put the scripts on the volume:
  $SCRIPTS/coherence_probe_v2.py
  $SCRIPTS/repobench_eval.py
  $SCRIPTS/rescore_verdicts_v2.py

--- SESSION ORDER -----------------------------------------------------

1. FORMAT CHECK — gates everything. Codestral is instructed; RepoBench
   is raw completion. Does it return one line or fenced prose?

   vllm serve $MODELS/codestral-mamba-7b --served-model-name codestral \\
     --max-model-len 32768 --gpu-memory-utilization 0.90 \\
     --no-enable-prefix-caching --port 8000

   Then send ~4k tokens of real Java to /v1/completions and look at the
   shape of what comes back. If it is not a bare continuation, the
   harness needs fence stripping and stop sequences.

2. COHERENCE PROBE — novel measurement, sets the ContextPacker budget.
   Trained at 256k; where does it actually stop being usable?

   python $SCRIPTS/coherence_probe_v2.py --model codestral --port 8000 \\
     --source <java corpus> --repeats 5 \\
     --targets 1000 4000 8000 16000 32000 64000 \\
     --out $RESULTS/codestral_gt.csv

   NOTE: Codestral's tokenizer is vocab 32,768 (Mistral), not GPT-NeoX
   50,277. Token counts are NOT comparable to the 130M runs. Never put
   both on one axis without saying so.

3. EFFICIENCY MATRIX — one device, one session, or the table is void.
   Concurrency at 1K/4K/8K/16K/32K for codestral, qwen7b, and (to
   reproduce Phase 1 on a second GPU) the 130M checkpoints.
   Read "Maximum concurrency for N tokens per request" from the log.

   --no-enable-prefix-caching for Mamba ONLY. With it on, the engine
   stores conv+SSM state per cached block and memory becomes a function
   of sequence length — destroying the O(1) property under measurement.
   Leave it ON for Transformers: that is their normal mode.

4. RQ2 — context sweep, both models, levels 2k..16k.
5. RQ4 — retrieval ablation at fixed budget, --top-k 1 and unrestricted.

--- FROM THE PILOT (§16.6), so you know what to expect ----------------

  * Context volume costs ~4 ES per snippet. Pack FEW snippets.
  * At 1.5B the oracle is worth +3.0 EM; MiniLM retrieval is worth ~0.
    The gap is retriever quality, not volume.
  * At 0.5B the oracle LOSES to no-context. Capacity gates whether
    cross-file context is usable at all, so nothing from the pilot
    transfers to 7B without measuring.

--- STOP THE POD between stages. Nothing above needs code written
    while the meter runs.
EOF
