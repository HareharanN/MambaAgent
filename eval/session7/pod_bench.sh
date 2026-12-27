#!/bin/bash
# Session 7, part 2 (pod, GPU exclusive): throughput runs 4-5 with power logging.
# Start only after every repair, HumanEvalFix and RepoBench run has finished.
# Started by laptop_run.sh once those are done.
source /workspace/venv/bin/activate
export VLLM_USE_FLASHINFER_SAMPLER=0 HF_HOME=/workspace/hf
R=/workspace/results; mkdir -p $R/bench $R/power; cd $R || exit 1
CM=/workspace/models/codestral-mamba-7b; QM=/workspace/models/qwen25-coder-7b-instruct
say() { echo "$(date +%T) $*"; }
stop() {
  pkill -f "vllm serve"
  for i in $(seq 24); do
    m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$m" -lt 2000 ] && return 0; sleep 5
  done
  pkill -9 -f "vllm serve"; pkill -9 -f EngineCore; sleep 10
}
up() {  # name log
  for i in $(seq 90); do
    curl -sf localhost:8000/v1/models >/dev/null && { say "$1 ready"; return 0; }
    pgrep -f "vllm serve" >/dev/null || { say "$1 FAILED"; tail -25 "$2"; return 1; }
    sleep 10
  done
  say "$1 timed out"; return 1
}
bench() {  # model tokenizer input output name
  nvidia-smi --query-gpu=timestamp,power.draw,utilization.gpu --format=csv,noheader,nounits \
    -lms 500 > "$R/power/$5.csv" & P=$!
  date +%s.%N > "$R/power/$5.start"
  vllm bench serve --backend openai --host 127.0.0.1 --port 8000 --model $1 --tokenizer $2 \
    --dataset-name random --random-input-len $3 --random-output-len $4 --ignore-eos \
    --num-prompts 64 --request-rate inf --seed 0 --percentile-metrics ttft,tpot,e2el \
    --metric-percentiles 50,95,99 --save-result --result-dir $R/bench --result-filename $5.json \
    > "$R/bench/$5.log" 2>&1
  date +%s.%N > "$R/power/$5.end"; kill $P; wait $P 2>/dev/null
  say "$5: $(grep -h 'Benchmark duration' "$R/bench/$5.log")"
}
passes() {  # model tokenizer runs...
  m=$1; t=$2; shift 2
  for N in "$@"; do
    bench $m $t 8000 256 ${m}_in8000_r$N
    bench $m $t 32000 256 ${m}_in32000_r$N
    bench $m $t 8000 2048 ${m}_in8000_out2048_r$N
    bench $m $t 30000 2048 ${m}_in30000_out2048_r$N
  done
}
stop
nohup vllm serve $CM --served-model-name codestral --max-model-len 32768 --max-num-seqs 128 \
  --gpu-memory-utilization 0.90 --no-enable-prefix-caching --port 8000 \
  > $R/server_codestral_bench_s7.log 2>&1 &
up codestral-bench $R/server_codestral_bench_s7.log && passes codestral $CM 4 5
stop
nohup vllm serve $QM --served-model-name qwen7b --max-model-len 32768 \
  --gpu-memory-utilization 0.90 --no-enable-prefix-caching --port 8000 \
  > $R/server_qwen7b_bench_s7.log 2>&1 &
up qwen-bench $R/server_qwen7b_bench_s7.log && passes qwen7b $QM 4 5
stop
# check: do Qwen's sampling defaults change the timing? separate folder, not pooled
nohup vllm serve $QM --served-model-name qwen7b --max-model-len 32768 \
  --gpu-memory-utilization 0.90 --no-enable-prefix-caching --generation-config vllm --port 8000 \
  > $R/server_qwen7b_benchneutral_s7.log 2>&1 &
if up qwen-bench-neutral $R/server_qwen7b_benchneutral_s7.log; then
  bench qwen7b $QM 8000 256 neutralcheck_in8000
  bench qwen7b $QM 8000 2048 neutralcheck_in8000_out2048
  mkdir -p $R/bench_neutralcheck && mv $R/bench/neutralcheck_* $R/bench_neutralcheck/
fi
stop
grep -h "Maximum concurrency" $R/server_*_s7.log
say "ALL DONE"
