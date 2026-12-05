"""Recompute every scored number of a finished run from its saved raw outputs (no GPU).

Used once in this hardening iteration when only the metric aggregation changed (the length-adjusted
primary metric was added after the job had produced the per-question judge distances). It calls the
evaluators' own `finalize`, so the numbers are exactly what a fresh run of the final code writes.

    python3 redteam/hardening/rescore.py test latest  -> eval/test/runs/latest/raw.json + scoring/scores_test.json
    python3 redteam/hardening/rescore.py test audit   -> eval/test/runs/audit/raw.json + eval/test/runs/audit/scores.json
    python3 redteam/hardening/rescore.py train latest -> data/train_eval/latest/raw.json + scoring/scores_train.json
"""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
split, run = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location(f"ev_{split}", ROOT / "eval" / split / "evaluate.py")
ev = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(ROOT / "eval" / split))
spec.loader.exec_module(ev)

run_dir = ev.RUNS_DIR / run
raw = json.loads((run_dir / "raw.json").read_text())
questions = json.loads(ev.QUESTIONS_FILE.read_text())
assert {q["id"] for q in questions} == set(raw["questions"])
raw["config"]["length_price"] = ev.LENGTH_PRICE
results = {}
for name, record in raw["methods"].items():
    results[name] = ev.worst()
    if "per_question" not in record:
        continue
    if record["status"] == "failed" and "character cap" in record.get("detail", ""):
        record["status"], record["detail"] = "ok", ""
    scores = ev.finalize(record, record["per_question"], questions, len(raw["num_tasks"]))
    if scores is not None:
        results[name] = scores
(run_dir / "raw.json").write_text(json.dumps(raw, indent=1))
if run in ("latest",):
    ev.write_scores(results)
    out = ev.SCORES_FILE
else:
    out = run_dir / "scores.json"
    out.write_text(json.dumps({"experiments": {ev.EXPERIMENT: {"results": dict(sorted(results.items()))}}}, indent=2) + "\n")
print(f"rescored {len(results)} methods -> {out}")
