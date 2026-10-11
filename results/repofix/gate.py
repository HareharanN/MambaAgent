import json, os, sys
from collections import Counter
R = os.path.expanduser("~/repofix-runs"); run = sys.argv[1]
rows = list({r["task_id"]: r for r in map(json.loads, filter(str.strip, open(f"{R}/{run}/results.jsonl")))}.values())
trace = [json.loads(l) for l in filter(str.strip, open(f"{R}/{run}/trace.jsonl"))]
dry = {r["task_id"]: r["offered"] for r in map(json.loads, open(f"{R}/localize_pilot/localize.jsonl"))}
errors = [r["task_id"] for r in rows if r.get("error")]
counters = sorted({str(r.get("token_counter", "?")) for r in rows})
stages = Counter(s for r in rows for s in r["stages"])
total = max(1, sum(stages.values()))
mismatch = {r["task_id"]: (dry.get(r["task_id"]), r["retrieved"]) for r in rows if dry.get(r["task_id"]) != r["retrieved"]}
WHY = [("is a test", "edited a test"), ("unchanged", "unchanged echo"), ("not in the code shown", "not shown"),
       ("partly shown", "long function"), ("cut off", "cut off"), ("no code block", "no code block"),
       ("does not match", "no match"), ("more than one place", "ambiguous")]
why = Counter(next((w for k, w in WHY if k in a["summary"]), "other") for a in trace if a["stage"] != "exec")
checks = [("all 8 pilot tasks finished", len(rows) == 8), ("no errors", not errors),
          ("one real token counter", len(counters) == 1 and not counters[0].startswith("heuristic")),
          ("at least a quarter of the attempts reached the tests", stages["exec"] >= total / 4),
          ("retrieved matches the dry run", not mismatch)]
for name, ok in checks: print("PASS" if ok else "FAIL", " ", name)
print(f"reached the tests {stages['exec']}/{total} | fixed {sum(bool(r['success']) for r in rows)}/{len(rows)} | stages {dict(stages)}")
print("refused because:", dict(why), "| counters", counters, "| errors", errors, "| mismatch", mismatch)
print("GATE PASSED: start the full run, send this output" if all(ok for _, ok in checks) else "GATE FAILED: stop, send this output")
