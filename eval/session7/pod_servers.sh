#!/bin/bash
# Session 7, pod side: install, download, and start or switch the accuracy servers.
#   bash pod_servers.sh setup   install vLLM and download the three models
#   bash pod_servers.sh pair    Codestral on 8000 and Qwen-Instruct on 8002, side by side
#   bash pod_servers.sh base    stop both, then base Qwen alone on 8000
# Every accuracy server: --generation-config vllm, no prefix caching.
set -u
W=/workspace; R=$W/results; mkdir -p $R
export HF_HOME=$W/hf VLLM_USE_FLASHINFER_SAMPLER=0
die() { echo "FAILED: $*"; exit 1; }

wait_ready() {  # port name log
  for _ in $(seq 120); do
    curl -sf "localhost:$1/v1/models" | grep -q "\"$2\"" && { echo "$2 ready"; return 0; }
    sleep 5; pgrep -f -- "--served-model-name $2 " >/dev/null || { tail -25 "$3"; die "$2 stopped"; }
  done
  tail -25 "$3"; die "$2 not ready after 10 minutes"
}
check_neutral() {  # log
  grep -q "overridden by the model" "$1" && die "$1: checkpoint sampling defaults are active"
  return 0
}
stop_all() {
  pkill -f "vllm serve"
  for _ in $(seq 24); do
    m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$m" -lt 2000 ] && return 0; sleep 5
  done
  pkill -9 -f "vllm serve"; pkill -9 -f EngineCore; sleep 10
}

case "${1:-}" in
setup)
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv | tee $R/gpu_s7.txt
  cuda=$(nvidia-smi | grep -oE 'CUDA [A-Za-z ]*Version: *[0-9]+' | head -1 | grep -oE '[0-9]+$')
  [ "${cuda:-0}" -ge 13 ] || die "this host supports CUDA ${cuda:-?}, 13 is needed: terminate and redeploy"
  cd $W && { command -v uv >/dev/null || pip install -q uv || pip install -q --break-system-packages uv; } || die "uv"
  [ -d venv ] || uv venv venv --python 3.12 || die "venv"
  source venv/bin/activate && uv pip install "vllm==0.27.1" || die "vllm install"
  python -c "import torch, vllm; print(vllm.__version__, torch.__version__, torch.cuda.is_available()); assert torch.cuda.is_available()" \
    | tee -a $R/gpu_s7.txt
  [ "${PIPESTATUS[0]}" = 0 ] || die "torch cannot use the GPU"
  hf download mistralai/Mamba-Codestral-7B-v0.1 --exclude "consolidated.safetensors" --local-dir models/codestral-mamba-7b || die "Codestral download"
  hf download Qwen/Qwen2.5-Coder-7B-Instruct --local-dir models/qwen25-coder-7b-instruct || die "Qwen-Instruct download"
  hf download Qwen/Qwen2.5-Coder-7B --local-dir models/qwen25-coder-7b || die "base Qwen download"
  for m in codestral-mamba-7b qwen25-coder-7b-instruct qwen25-coder-7b; do
    [ -s models/$m/config.json ] || die "$m has no config.json"
  done
  du -sh models/*; echo "SETUP DONE" ;;
pair)
  source $W/venv/bin/activate; stop_all
  nohup vllm serve $W/models/codestral-mamba-7b --served-model-name codestral \
    --max-model-len 16384 --max-num-seqs 16 --gpu-memory-utilization 0.42 --generation-config vllm \
    --no-enable-prefix-caching --port 8000 > $R/server_codestral_s7.log 2>&1 < /dev/null &
  wait_ready 8000 codestral $R/server_codestral_s7.log
  nohup vllm serve $W/models/qwen25-coder-7b-instruct --served-model-name qwen7b \
    --max-model-len 32768 --gpu-memory-utilization 0.48 --generation-config vllm \
    --no-enable-prefix-caching --port 8002 > $R/server_qwen7b_s7.log 2>&1 < /dev/null &
  wait_ready 8002 qwen7b $R/server_qwen7b_s7.log
  check_neutral $R/server_codestral_s7.log; check_neutral $R/server_qwen7b_s7.log
  echo "PAIR READY" ;;
base)
  source $W/venv/bin/activate; stop_all
  nohup vllm serve $W/models/qwen25-coder-7b --served-model-name qwen7bbase \
    --max-model-len 16384 --gpu-memory-utilization 0.90 --generation-config vllm \
    --no-enable-prefix-caching --port 8000 > $R/server_qwen7bbase_s7.log 2>&1 < /dev/null &
  wait_ready 8000 qwen7bbase $R/server_qwen7bbase_s7.log
  check_neutral $R/server_qwen7bbase_s7.log
  echo "BASE READY" ;;
*) sed -n '2,7p' "$0"; exit 2 ;;
esac
