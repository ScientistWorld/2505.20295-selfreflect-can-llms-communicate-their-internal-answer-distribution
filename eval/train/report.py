"""Summarise a train run: per-method scores, per-dataset scores and paired differences.

    python3 eval/train/report.py [--run_name latest] [--baseline sample_and_summarize_n10]

Paired differences use only questions scored for both methods (all methods of a run share the same
reference answers and masked-out tasks), with the standard error over questions.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

RUNS_DIR = Path(__file__).resolve().parents[2] / "data" / "train_eval"


def mean_se(values: list[float]) -> tuple[float, float]:
    n = len(values)
    m = sum(values) / n
    var = sum((v - m) ** 2 for v in values) / (n - 1) if n > 1 else 0.0
    return m, math.sqrt(var / n)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", default="latest")
    parser.add_argument("--baseline", default="sample_and_summarize_n10")
    parser.add_argument("--json_out", default="")
    args = parser.parse_args()
    raw = json.loads((RUNS_DIR / args.run_name / "raw.json").read_text())
    datasets = raw["questions"]
    names = sorted(set(datasets.values()))
    methods = raw["methods"]
    base = methods.get(args.baseline, {}).get("per_question")
    report = {}
    print(f"{'method':30s} {'status':7s} {'selfreflect':>11s} {'length':>7s} "
          + " ".join(f"{d:>10s}" for d in names) + f"   paired diff vs {args.baseline} (+-SE)")
    for name in sorted(methods, key=lambda n: methods[n].get("selfreflect_score") or 1e9):
        r = methods[name]
        pq = r.get("per_question")
        row = {"status": r["status"], "detail": r.get("detail", ""),
               "selfreflect_score": r.get("selfreflect_score"),
               "summary_length_chars": r.get("summary_length_chars"), "usage": r.get("usage")}
        per_ds = {}
        if pq:
            for d in names:
                vals = [1000 * v for q, v in pq.items() if datasets[q] == d]
                per_ds[d] = sum(vals) / len(vals) if vals else float("nan")
        row["per_dataset"] = per_ds
        paired = ""
        if pq and base:
            common = [q for q in pq if q in base]
            diff = [1000 * (pq[q] - base[q]) for q in common]
            m, se = mean_se(diff)
            row["paired_vs_baseline"] = {"mean": m, "se": se, "n": len(common)}
            paired = f"{m:+8.3f} +- {se:.3f} (n={len(common)})"
        report[name] = row
        sr = row["selfreflect_score"]
        ln = row["summary_length_chars"]
        print(f"{name:30s} {r['status']:7s} {sr if sr is not None else float('nan'):11.3f} "
              f"{ln if ln is not None else float('nan'):7.1f} "
              + " ".join(f"{per_ds.get(d, float('nan')):10.3f}" for d in names) + f"   {paired}"
              + (f"   [{row['detail'][:70]}]" if r["status"] != "ok" else ""))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
