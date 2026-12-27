#!/bin/bash
# Session 7, laptop side: every run after the pod is set up, in order, unattended.
#   bash laptop_run.sh <IP> <PORT>
# Safe to rerun after any failure: finished work is skipped and runs resume.
#   1. repair (three conditions) and HumanEvalFix, both models side by side;
#      Codestral's RepoBench at the end of its line
#   2. base Qwen on RepoBench
#   3. throughput runs 4-5 with power logging (GPU otherwise idle)
#   4. copy the pod's results back
set -u
[ $# = 2 ] || { sed -n '2,10p' "$0"; exit 2; }
IP=$1; PORT=$2; HERE=$(cd "$(dirname "$0")" && pwd)
KEY=${KEY:-$HOME/.ssh/id_ed25519}; S=${S:-$HOME/repofix-runs/s7}
T=${T:-$HOME/repofix-repos/tasks.jsonl}; WAIT=${WAIT:-30}
RT=$HERE/../../results/repobench/tasks_java_8k.jsonl
[ -s "$RT" ] || RT=$HOME/artifact/results/repobench/tasks_java_8k.jsonl
RB_PY=$HERE/../repobench_eval.py
OPTS=(-o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ConnectTimeout=20 -i "$KEY")
say() { echo "$(date +%T) $*" | tee -a "$S/logs/session.log"; }
stop() { say "STOPPED: $*"; say "The pod is still billing. Fix this and rerun, or terminate the pod."; exit 1; }
pod() { ssh "${OPTS[@]}" -p "$PORT" "root@$IP" "$@"; }
mkdir -p "$S/logs"

# ---- checks before anything runs
[ -s "$T" ] && [ -s "$RT" ] || stop "task files missing ($T, $RT)"
docker info >/dev/null 2>&1 || stop "Docker is not running"
command -v mambaagent-repofix >/dev/null || stop "activate the venv first: source ~/mambaagent/.venv/bin/activate"
pod true || stop "cannot reach the pod"
scp -q "${OPTS[@]}" -P "$PORT" "$HERE"/pod_servers.sh "$HERE"/pod_bench.sh "root@$IP:/workspace/" || stop "copying scripts"

# ---- tunnel that reopens itself; the clients wait about a minute for it
( while true; do
    ssh "${OPTS[@]}" -o ExitOnForwardFailure=yes -N -L 8001:localhost:8000 -L 8003:localhost:8002 \
      -p "$PORT" "root@$IP" >> "$S/logs/tunnel.log" 2>&1
    echo "$(date +%T) tunnel closed, reopening" >> "$S/logs/tunnel.log"; sleep 3
  done ) & TUNNEL=$!
trap 'k=$(pgrep -P $TUNNEL); kill $TUNNEL $k 2>/dev/null' EXIT

serves() {  # port name
  for _ in $(seq 20); do curl -sf -m 10 "localhost:$1/v1/models" | grep -q "\"$2\"" && return 0; sleep 3; done
  return 1
}
complete() {  # results.jsonl n : n distinct tasks, none with an error
  python - "$1" "$2" <<'PY'
import json, sys
try:
    rows = {r["task_id"]: r for r in map(json.loads, filter(str.strip, open(sys.argv[1])))}
except OSError:
    sys.exit(1)
sys.exit(0 if len(rows) == int(sys.argv[2]) and not any(r.get("error") for r in rows.values()) else 1)
PY
}
run() {  # log tasks outdir command...
  local log=$S/logs/$1.log n=$2 out=$S/$3 name=$3; shift 3
  for try in 1 2 3 4 5; do
    if complete "$out/results.jsonl" "$n"; then say "$name: complete, $n tasks, no errors"; return 0; fi
    say "$name: start (try $try)"
    "$@" --out "$out" >> "$log" 2>&1
    complete "$out/results.jsonl" "$n" || sleep "$WAIT"
  done
  complete "$out/results.jsonl" "$n" && { say "$name: complete, $n tasks, no errors"; return 0; }
  say "$name: NOT COMPLETE after 5 tries, see $log"; return 1
}
repobench() {  # model tokenizer
  local csv=$S/$1_sweep_b8192.csv log=$S/logs/repobench_$1.log
  for try in 1 2 3 4 5; do
    [ -s "$csv" ] && { say "repobench $1: complete"; return 0; }
    say "repobench $1: start (try $try)"
    if python "$RB_PY" --model "$1" --tokenizer "$2" --port 8001 --level 8k --limit 200 \
         --budget 8192 --context-mode retrieve --context-position adjacent --top-k 0 \
         --tasks-file "$RT" --out "$csv.tmp" > "$log" 2>&1 \
       && grep -q "request errors    : 0/200" "$log" && grep -q "tokenizer mismatch: 0/200" "$log"; then
      mv "$csv.tmp" "$csv"
    else
      sleep "$WAIT"
    fi
  done
  [ -s "$csv" ] && { say "repobench $1: complete"; return 0; }
  say "repobench $1: NOT COMPLETE after 5 tries, see $log"; return 1
}

CT=mistralai/Mamba-Codestral-7B-v0.1; QT=Qwen/Qwen2.5-Coder-7B-Instruct
C=(--base-url http://localhost:8001 --model codestral --format mistral --tokenizer "$CT" --budget 16384)
Q=(--base-url http://localhost:8003 --model qwen7b --format chatml --tokenizer "$QT" --budget 16384)

if [ ! -e "$S/logs/pair.done" ]; then
  if ! { serves 8001 codestral && serves 8003 qwen7b; }; then
    say "starting both servers"; pod "bash /workspace/pod_servers.sh pair" 2>&1 | tee -a "$S/logs/servers.log" | tail -3
    serves 8001 codestral && serves 8003 qwen7b || stop "the servers did not come up"
  fi
  say "both servers answer through the tunnel"
  ( ok=0
    run codestral 64 repofix_codestral mambaagent-repofix --tasks "$T" "${C[@]}" || ok=1
    run codestral 64 repofix_codestral_goldonly mambaagent-repofix --tasks "$T" "${C[@]}" --regions gold-only || ok=1
    run codestral 64 repofix_codestral_goldin mambaagent-repofix --tasks "$T" "${C[@]}" --regions gold-in || ok=1
    run codestral 164 hefix_codestral mambaagent-hefix "${C[@]}" || ok=1
    repobench codestral $CT || ok=1
    exit $ok ) & L1=$!
  ( ok=0
    run qwen 64 repofix_qwen7b mambaagent-repofix --tasks "$T" "${Q[@]}" || ok=1
    run qwen 64 repofix_qwen7b_goldonly mambaagent-repofix --tasks "$T" "${Q[@]}" --regions gold-only || ok=1
    run qwen 64 repofix_qwen7b_goldin mambaagent-repofix --tasks "$T" "${Q[@]}" --regions gold-in || ok=1
    run qwen 164 hefix_qwen7b mambaagent-hefix "${Q[@]}" || ok=1
    exit $ok ) & L2=$!
  wait $L1; a=$?; wait $L2; b=$?
  [ $a = 0 ] && [ $b = 0 ] || stop "part 1 is not complete"
  touch "$S/logs/pair.done"
fi
say "PART 1 DONE: repair, HumanEvalFix, Codestral RepoBench"

if [ ! -s "$S/qwen7bbase_sweep_b8192.csv" ]; then
  say "starting base Qwen"; pod "bash /workspace/pod_servers.sh base" 2>&1 | tee -a "$S/logs/servers.log" | tail -2
  serves 8001 qwen7bbase || stop "base Qwen did not come up"
  repobench qwen7bbase Qwen/Qwen2.5-Coder-7B || stop "part 2 is not complete"
fi
say "PART 2 DONE: base Qwen RepoBench"

state() { pod "grep -q 'ALL DONE' /workspace/results/run_s7.log 2>/dev/null && echo done || { pgrep -f '[p]od_bench.sh' >/dev/null && echo running || echo idle; }"; }
if [ "$(state)" = idle ]; then
  say "starting the throughput runs"
  pod "nohup bash /workspace/pod_bench.sh > /workspace/results/run_s7.log 2>&1 < /dev/null &"; sleep 5
fi
idle=0
while true; do
  st=$(state)
  [ "$st" = "done" ] && break
  if [ "$st" = idle ]; then idle=$((idle + 1)); else idle=0; fi
  [ $idle -ge 3 ] && stop "the throughput script ended early; see /workspace/results/run_s7.log"
  sleep $((WAIT * 2))
done
say "PART 3 DONE: throughput and power"

mkdir -p "$S/pod"
scp -q -r "${OPTS[@]}" -P "$PORT" "root@$IP:/workspace/results/*" "$S/pod/" || stop "copying results back"
python - "$S/pod" <<'PY' || stop "the copied throughput files are incomplete"
import json, sys
from pathlib import Path
p = Path(sys.argv[1]); bad = []
for m in ("codestral", "qwen7b"):
    for cell in ("in8000", "in32000", "in8000_out2048", "in30000_out2048"):
        for n in (4, 5):
            name = f"{m}_{cell}_r{n}"
            try:
                d = json.loads((p / "bench" / f"{name}.json").read_text())
                power = (p / "power" / f"{name}.csv").read_text().splitlines()
                if d["completed"] != 64 or len(power) < 2 * d["duration"] * 0.8:
                    bad.append(f"{name}: {d['completed']} requests, {len(power)} power samples")
            except (OSError, ValueError, KeyError) as exc:
                bad.append(f"{name}: {type(exc).__name__}")
print("\n".join(bad) or "all 16 throughput runs have 64 requests and a full power log")
sys.exit(1 if bad else 0)
PY
say "ALL DONE. Results are in $S. TERMINATE THE POD NOW and delete its volume."
