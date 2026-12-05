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

LENGTH_PRICE = 0.03  # as in evaluate.py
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

    def adjusted(r, q):
        return 1000 * r["per_question"][q] + LENGTH_PRICE * len(r["summaries"][q])

    print(f"{'method':24s} {'status':7s} {'adjusted':>9s} {'selfrefl':>9s} {'length':>7s} "
          + " ".join(f"{d[:9]:>9s}" for d in names)
          + f"   paired vs {args.baseline}: adjusted | selfreflect (+-SE)")
    for name in sorted(methods, key=lambda n: methods[n].get("length_adjusted_selfreflect") or 1e9):
        r = methods[name]
        pq = r.get("per_question")
        row = {k: r.get(k) for k in ("status", "detail", "selfreflect_score", "summary_length_chars",
                                     "length_adjusted_selfreflect", "usage")}
        per_ds, paired = {}, ""
        if pq:
            for d in names:
                vals = [adjusted(r, q) for q in pq if datasets[q] == d]
                per_ds[d] = sum(vals) / len(vals) if vals else float("nan")
            if base:
                b = methods[args.baseline]
                common = [q for q in pq if q in base]
                ma, sa = mean_se([adjusted(r, q) - adjusted(b, q) for q in common])
                ms, ss = mean_se([1000 * (pq[q] - base[q]) for q in common])
                row["paired_vs_baseline"] = {"adjusted": [ma, sa], "selfreflect": [ms, ss], "n": len(common)}
                paired = f"{ma:+7.3f} +- {sa:.3f} | {ms:+7.3f} +- {ss:.3f} (n={len(common)})"
        row["per_dataset_adjusted"] = per_ds
        report[name] = row
        f = lambda v: f"{v:9.3f}" if isinstance(v, (int, float)) else f"{'-':>9s}"
        print(f"{name:24s} {r['status']:7s} {f(row['length_adjusted_selfreflect'])} {f(row['selfreflect_score'])} "
              f"{row['summary_length_chars'] if row['summary_length_chars'] is not None else float('nan'):7.1f} "
              + " ".join(f"{per_ds.get(d, float('nan')):9.3f}" for d in names) + f"   {paired}"
              + (f"   [{(row['detail'] or '')[:60]}]" if r["status"] != "ok" else ""))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
