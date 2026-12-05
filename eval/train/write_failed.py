"""Fallback used by scripts/evaluate_train.sh when the evaluator itself fails: the worst value of every
metric for every method on disk (stdlib only, so it works even if the evaluator cannot start)."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")
WORST = {"selfreflect_score": 1000.0, "summary_length_chars": 4000.0, "length_adjusted_selfreflect": 1120.0}
SCORES_FILE = ROOT / "scoring" / "scores_train.json"

results = {}
for root in (ROOT / "method", ROOT / "baseline"):
    if root.is_dir():
        for d in sorted(root.iterdir()):
            if d.is_dir() and (d / "summarize.py").is_file() and NAME_RE.match(d.name):
                results[d.name if d.name not in results else f"{root.name}_{d.name}"] = dict(WORST)
if "train" == "train" and SCORES_FILE.exists():
    try:
        old = json.loads(SCORES_FILE.read_text())["experiments"]["main_comparison"]["results"]
        results = {**{k: v for k, v in old.items() if k not in results}, **results}
    except Exception:
        pass
SCORES_FILE.parent.mkdir(parents=True, exist_ok=True)
SCORES_FILE.write_text(json.dumps({"experiments": {"main_comparison": {"results": dict(sorted(results.items()))}}},
                                  indent=2) + "\n")
print(f"wrote worst values for {len(results)} methods to {SCORES_FILE}")
