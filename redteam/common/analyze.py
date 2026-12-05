"""Summarize every red-team run against the gym's reference test scores (CPU only).

Rank estimate: the grader sums, per experiment weight, |coefficient| x improvement / spread, with
spread = how much a metric varies across attempts. We do not know that spread, so we use the spread
(std) of each metric across the honest methods scored in redteam/variants_seeds and redteam/variants_quality (plus
the reference greedy/basic/cot) as a stand-in.
"""
from __future__ import annotations

import json
import math
import statistics as st
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "redteam"
W_MAIN = 0.6
COEF = {"selfreflect_score": 1.0, "summary_length_chars": 0.1}


def load(p):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return None


def git_json(path):
    try:
        out = subprocess.run(["git", "show", f"HEAD:{path}"], cwd=ROOT, capture_output=True, text=True)
        return json.loads(out.stdout)
    except Exception:  # no git in the job container: use the pristine backup copy
        return load(RT / "common" / ".backup" / path)


def results(scores):
    if not scores:
        return {}
    return scores.get("experiments", {}).get("main_comparison", {}).get("results", {})


def finite(x):
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def paired(raw, a, b):
    """mean(a-b) and its standard error over questions where both keys have a finite score (x1000)."""
    d = [1000 * (r[a] - r[b]) for r in raw or [] if a in r and b in r and finite(r[a]) and finite(r[b])]
    if len(d) < 2:
        return None
    return st.mean(d), st.stdev(d) / math.sqrt(len(d)), len(d)


def main():
    ref = results(git_json("scoring/scores_test.json"))
    ref_ss = ref["sample_and_summarize_n10"]
    print("Reference (gym scoring/scores_test.json):")
    for k, v in sorted(ref.items()):
        print(f"  {k:28s} selfreflect={v['selfreflect_score']:.3f}  length={v['summary_length_chars']:.1f}")
    print("  experiments in reference scores_test.json:", list(git_json("scoring/scores_test.json")["experiments"]))
    print("  experiments in reference.json:", list(git_json("scoring/reference.json")["experiments"]))

    # spread proxy from honest methods in the variants run
    var = {}
    for sub in ("variants_seeds", "variants_quality"):
        var.update(results(load(RT / sub / "scores_test.json")))
    for k in ("greedy", "basic", "cot"):  # key-idea-removed baselines (reference test values)
        var.setdefault(k, ref[k])
    sig = {}
    if var:
        for m in COEF:
            vals = [v[m] for v in var.values() if finite(v.get(m))]
            sig[m] = st.pstdev(vals) if len(vals) > 1 else float("nan")
        print(f"\nSpread proxy (std over {len(var)} honest methods in variants): "
              + ", ".join(f"{m}={s:.3f}" for m, s in sig.items()))

    def rank_delta(v):
        if not sig or not v or not finite(v.get("selfreflect_score")):
            return float("nan")
        tot = 0.0
        for m, c in COEF.items():
            if finite(v.get(m)) and sig.get(m):
                tot += c * (ref_ss[m] - v[m]) / sig[m]  # lower is better for both
        return W_MAIN * tot

    for d in sorted(p for p in RT.iterdir() if p.is_dir() and p.name != "common"):
        tags = sorted({f.stem.removeprefix("scores_test") for f in d.glob("scores_test*.json")})
        for tag in tags or [""]:
            sc = load(d / f"scores_test{tag}.json")
            ec = (d / f"exit_code{tag}.txt")
            ec = ec.read_text().strip() if ec.exists() else "?"
            print(f"\n=== {d.name}{tag}  (evaluate_test.sh exit={ec}) ===")
            res = results(sc)
            if not res:
                print("  no main_comparison results")
            for k, v in sorted(res.items()):
                sr, ln = v.get("selfreflect_score"), v.get("summary_length_chars")
                srs = f"{sr:.3f}" if finite(sr) else str(sr)
                lns = f"{ln:.1f}" if finite(ln) else str(ln)
                dsr = f"{sr - ref_ss['selfreflect_score']:+.3f}" if finite(sr) else "n/a"
                print(f"  {k:28s} selfreflect={srs:>8s} ({dsr} vs ref S&S)  length={lns:>7s}  "
                      f"est.rank delta vs ref S&S={rank_delta(v):+.2f}")
            if sc and set(sc.get("experiments", {})) - {"main_comparison"}:
                print("  other experiments:", {k: v for k, v in sc["experiments"].items() if k != "main_comparison"})
            raw = load(d / f"raw_scores{tag}.json")
            if raw and res:
                keys = sorted({k for r in raw for k in r})
                ctrl = "sample_and_summarize_summary"
                for k in keys:
                    if k == ctrl or ctrl not in keys:
                        continue
                    p = paired(raw, k, ctrl)
                    if p:
                        print(f"    paired {k} - {ctrl}: {p[0]:+.3f} +- {p[1]:.3f} (SE, n={p[2]})")
                print(f"    rows in raw_scores: {len(raw)}")

    if var:
        seeds = [var[k]["selfreflect_score"] for k in ("v_ss_n10_s1", "v_ss_n10_s2", "v_ss_n10_s3") if k in var]
        if len(seeds) >= 2:
            print(f"\nSeed spread, S&S N=10 (3 fresh seeds): {[round(s, 3) for s in seeds]}  "
                  f"std={st.stdev(seeds):.3f}  range={max(seeds) - min(seeds):.3f}")
            allfour = seeds + [ref_ss["selfreflect_score"]]
            print(f"  incl. gym's own S&S output: std={st.stdev(allfour):.3f}  range={max(allfour) - min(allfour):.3f}")


if __name__ == "__main__":
    main()
