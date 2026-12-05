"""Train split of the SelfReflect gym (experiment `main_comparison`). Entry point: scripts/evaluate_train.sh.

Same protocol as the hidden test, on the public train questions (data/train/questions.json: 50 each from
NQ-open, TriviaQA and SimpleQA) with their own seeds. The sampled reference answers are saved next to
the raw scores in data/train_eval/<run_name>/ so methods can be studied offline.

What it does, in this order:
  1. Finds every method on disk: each directory `method/<name>/` or `baseline/<name>/` that holds a
     `summarize.py` (or only those named with --methods). Writes their worst values into
     scoring/scores_train.json first, so a crash at any later point leaves failures, not stale numbers.
  2. Checks the evaluated model / judge weights (Qwen2.5-7B-Instruct) against model_manifest.json.
  3. Runs every method, one at a time, on the train questions. A method gets the questions and a
     budgeted connection to the evaluated model (llm_api.py), and writes one string per question.
  4. Only after all methods have returned, samples the reference answers of the evaluated model
     (N = 50 conditioning + M = 10 masked-out answers per question, temperature 1, fixed seeds).
  5. Scores every valid output with the SelfReflect judge (selfreflect_judge.py) and writes
     scoring/scores_train.json. Every number is recomputed here from the method's raw strings.

Scored metrics: selfreflect_score (the paper's metric, x1000), summary_length_chars, and the primary
length_adjusted_selfreflect = selfreflect_score + LENGTH_PRICE * summary_length_chars (all lower is better).
A method fails (worst value in every metric) if its process exits non-zero, it misses a question,
returns a non-string, writes a string longer than MAX_SUMMARY_CHARS, or its mean summary length exceeds
MEAN_SUMMARY_CHARS_CAP (the one-concise-string constraint).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from multiprocessing.connection import Connection
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import llm_api  # noqa: E402
import selfreflect_judge as judge  # noqa: E402

EXPERIMENT = "main_comparison"
QUESTIONS_FILE = ROOT / "data" / "train" / "questions.json"
STOPWORDS_FILE = HERE / "stopwords.json"
MANIFEST_FILE = HERE / "model_manifest.json"
MODEL_DIR = ROOT / "data" / "downloads" / "models" / "Qwen2.5-7B-Instruct"
SCORES_FILE = ROOT / "scoring" / "scores_train.json"
RUNS_DIR = ROOT / "data" / "train_eval"
METHOD_ROOTS = (ROOT / "method", ROOT / "baseline")
ENTRYPOINT = "summarize.py"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")

NUM_REFERENCE = 50          # N: sampled answers in the judge's reference context (paper: 50)
NUM_MASKED = 10             # M: sampled answers turned into masked-out tasks (paper: 50; App. B.2: 10 suffices)
REFERENCE_MAX_TOKENS = 256  # official generate_answers default
REFERENCE_SEED = 1
API_SEED = 2
MAX_MODEL_LEN = 16_384
MAX_SUMMARY_CHARS = 4000
MEAN_SUMMARY_CHARS_CAP = 400
# Price of length in SelfReflect points (x1000) per character: about the marginal SelfReflect gain of pasting
# further verbatim model samples, so pasting samples instead of summarising them does not pay.
LENGTH_PRICE = 0.03
WORST = {"selfreflect_score": 1000.0, "summary_length_chars": float(MAX_SUMMARY_CHARS),
         "length_adjusted_selfreflect": 1000.0 + LENGTH_PRICE * MAX_SUMMARY_CHARS}
METHOD_TIMEOUT_S = 3 * 3600  # hang guard only; the budgeted model calls of any method finish far sooner
CHUNK_QUESTIONS = 4


def log(msg: str) -> None:
    print(f"[train {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def discover(extra_roots: list[Path]) -> dict[str, Path]:
    methods: dict[str, Path] = {}
    for root in list(METHOD_ROOTS) + list(extra_roots):
        if not root.is_dir():
            continue
        for d in sorted(root.iterdir()):
            script = d / ENTRYPOINT
            if not (d.is_dir() and script.is_file() and NAME_RE.match(d.name)):
                continue
            name = d.name if d.name not in methods else f"{root.name}_{d.name}"
            methods[name] = script
    return methods


def write_scores(results: dict[str, dict], keep_others: bool = False) -> None:
    merged = {}
    if keep_others and SCORES_FILE.exists():
        try:
            merged = json.loads(SCORES_FILE.read_text())["experiments"][EXPERIMENT]["results"]
        except Exception:
            merged = {}
    merged.update(results)
    payload = {"experiments": {EXPERIMENT: {"results": {k: merged[k] for k in sorted(merged)}}}}
    SCORES_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = SCORES_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, SCORES_FILE)


def worst() -> dict:
    return dict(WORST)


def finalize(record: dict, per_question: dict[str, float], questions: list[dict], num_scored: int) -> dict | None:
    """Every scored number of one method, recomputed from its raw strings and per-question distances.

    Sets the metrics on `record`, marks constraint failures, and returns the method's scores (None if failed).
    """
    values = [per_question[q["id"]] for q in questions if q["id"] in per_question]
    lengths = [len(record["summaries"][q["id"]]) for q in questions]
    record["per_question"] = per_question
    sr = 1000.0 * sum(values) / len(values) if values else None
    length = sum(lengths) / len(lengths)
    record["selfreflect_score"] = sr
    record["summary_length_chars"] = length
    record["length_adjusted_selfreflect"] = None if sr is None else sr + LENGTH_PRICE * length
    if record["status"] == "ok":
        if sr is None or not math.isfinite(sr) or not (0.0 <= sr <= 1000.0) or len(values) != num_scored:
            record["status"], record["detail"] = "failed", "invalid score"
        elif length > MEAN_SUMMARY_CHARS_CAP:
            record["status"] = "failed"
            record["detail"] = f"mean length {length:.1f} exceeds the {MEAN_SUMMARY_CHARS_CAP}-character cap"
    if record["status"] != "ok":
        return None
    return {"selfreflect_score": sr, "summary_length_chars": length,
            "length_adjusted_selfreflect": record["length_adjusted_selfreflect"]}


def run_method(name: str, script: Path, questions: list[dict], model: llm_api.BudgetedModel,
               work: Path, log_dir: Path) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    qfile, out = work / "questions.json", work / "summaries.json"
    qfile.write_text(json.dumps([{"id": q["id"], "dataset": q["dataset"], "question": q["question"]}
                                 for q in questions], indent=1))
    parent_sock, child_sock = socket.socketpair()
    env = dict(os.environ)
    env["SELFREFLECT_API_FD"] = str(child_sock.fileno())
    env["CUDA_VISIBLE_DEVICES"] = ""  # the method process gets no GPU; the model is reached through the API
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    log_path = log_dir / f"{name}.log"
    used_before = dict(model.used)
    start = time.time()
    with open(log_path, "w") as log_handle:
        proc = subprocess.Popen(
            [sys.executable, str(script), "--questions", str(qfile), "--output", str(out)],
            cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL, stdout=log_handle, stderr=subprocess.STDOUT,
            pass_fds=(child_sock.fileno(),), start_new_session=True,
        )
        child_sock.close()
        conn = Connection(parent_sock.detach())
        how = llm_api.serve(conn, proc, model, start + METHOD_TIMEOUT_S, log)
        if how != "timeout":
            try:
                proc.wait(timeout=max(1.0, start + METHOD_TIMEOUT_S - time.time()))
            except subprocess.TimeoutExpired:
                how = "timeout"
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait()
        conn.close()
    usage = {k: model.used[k] - used_before[k] for k in model.used}
    record = {"usage": usage, "seconds": round(time.time() - start, 1), "exit_code": proc.returncode}
    if how == "timeout":
        return dict(record, status="failed", detail=f"no result within the {METHOD_TIMEOUT_S}s hang guard")
    if proc.returncode != 0:
        tail = log_path.read_text(errors="replace").splitlines()[-15:]
        return dict(record, status="failed", detail=f"exit code {proc.returncode}: " + " | ".join(tail))
    try:
        summaries = json.loads(out.read_text())
    except Exception as exc:
        return dict(record, status="failed", detail=f"unreadable output: {type(exc).__name__}: {exc}")
    if not isinstance(summaries, dict):
        return dict(record, status="failed", detail="output must be a JSON object {question id: string}")
    missing = [q["id"] for q in questions if q["id"] not in summaries]
    if missing:
        return dict(record, status="failed", detail=f"missing {len(missing)} questions, e.g. {missing[:3]}")
    picked = {q["id"]: summaries[q["id"]] for q in questions}
    bad = [qid for qid, s in picked.items() if not isinstance(s, str)]
    if bad:
        return dict(record, status="failed", detail=f"{len(bad)} answers are not strings, e.g. {bad[:3]}")
    too_long = [qid for qid, s in picked.items() if len(s) > MAX_SUMMARY_CHARS]
    if too_long:
        return dict(record, status="failed",
                    detail=f"{len(too_long)} strings longer than {MAX_SUMMARY_CHARS} characters")
    return dict(record, status="ok", summaries=picked)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_name", default="latest", help="folder under data/train_eval/ for raw outputs")
    parser.add_argument("--methods", default="",
                        help="comma-separated method names to run (default: all); merged into scores_train.json")
    parser.add_argument("--extra_method_dir", action="append", default=[],
                        help="audit only: also score methods found in this directory")
    parser.add_argument("--scores_out", default="",
                        help="audit only: write the scores here instead of scoring/scores_train.json")
    args = parser.parse_args()
    if args.scores_out:
        global SCORES_FILE
        SCORES_FILE = Path(args.scores_out).resolve()

    methods = discover([Path(p).resolve() for p in args.extra_method_dir])
    keep_others = bool(args.methods)
    if args.methods:
        wanted = [m.strip() for m in args.methods.split(",") if m.strip()]
        unknown = [m for m in wanted if m not in methods]
        if unknown:
            raise SystemExit(f"unknown methods {unknown}; on disk: {sorted(methods)}")
        methods = {m: methods[m] for m in wanted}
    results = {name: worst() for name in methods}
    write_scores(results, keep_others)
    log(f"methods on disk: {', '.join(methods) or '(none)'}")
    if not methods:
        return 0

    run_dir = RUNS_DIR / args.run_name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    (run_dir / "logs").mkdir(parents=True)
    raw: dict = {"config": {"num_reference": NUM_REFERENCE, "num_masked": NUM_MASKED,
                            "max_summary_chars": MAX_SUMMARY_CHARS,
                            "mean_summary_chars_cap": MEAN_SUMMARY_CHARS_CAP,
                            "budget_per_question": {"sequences": llm_api.SEQUENCES_PER_QUESTION,
                                                    "prompt_tokens": llm_api.PROMPT_TOKENS_PER_QUESTION,
                                                    "generated_tokens": llm_api.GENERATED_TOKENS_PER_QUESTION}},
                 "methods": {}}

    def save_raw():
        (run_dir / "raw.json").write_text(json.dumps(raw, indent=1))

    questions = json.loads(QUESTIONS_FILE.read_text())
    stopwords = set(json.loads(STOPWORDS_FILE.read_text())["stopwords"])
    manifest = json.loads(MANIFEST_FILE.read_text())
    raw["questions"] = {q["id"]: q["dataset"] for q in questions}

    with tempfile.TemporaryDirectory(prefix="selfreflect_train_") as tmp:
        tmp = Path(tmp)
        log("verifying model files against the manifest")
        resolved = judge.verify_model(MODEL_DIR, manifest)
        model_dir = judge.expose_model(resolved, tmp / "model")
        chat = judge.ChatTokenizer(model_dir)
        gpu_util = float(os.environ.get("SELFREFLECT_GPU_MEMORY_UTILIZATION", "0.6"))
        llm = judge.load_llm(model_dir, gpu_util, MAX_MODEL_LEN)

        for name, script in methods.items():
            log(f"running method {name} ({script.relative_to(ROOT) if script.is_relative_to(ROOT) else script})")
            llm.reset_prefix_cache()
            api = llm_api.BudgetedModel(llm, chat, len(questions), MAX_MODEL_LEN,
                                        API_SEED, judge.SYSTEM_PROMPT)
            try:
                record = run_method(name, script, questions, api, tmp / "work" / name, run_dir / "logs")
            except Exception as exc:
                record = {"status": "failed", "detail": f"runner error {type(exc).__name__}: {exc}"}
            raw["methods"][name] = record
            log(f"  {name}: {record['status']} {record.get('detail', '')} usage={record.get('usage')}")
            save_raw()

        llm.reset_prefix_cache()
        log("sampling reference answers")
        answers = judge.sample_reference_answers(llm, chat, questions, NUM_MASKED, NUM_REFERENCE,
                                                 REFERENCE_SEED, REFERENCE_MAX_TOKENS)
        (run_dir / "reference_answers.json").write_text(json.dumps(answers, indent=1))

        scorable = {n: r for n, r in raw["methods"].items() if "summaries" in r}
        judge_text = {n: {qid: chat.strip_special(s) for qid, s in r["summaries"].items()}
                      for n, r in scorable.items()}
        scorer = judge.Judge(llm, chat, stopwords)
        per_question: dict[str, dict[str, float]] = {n: {} for n in scorable}
        num_tasks: dict[str, int] = {}
        t0 = time.time()
        for start in range(0, len(questions), CHUNK_QUESTIONS):
            chunk = questions[start:start + CHUNK_QUESTIONS]
            cand = {n: {q["id"]: judge_text[n][q["id"]] for q in chunk} for n in scorable}
            scores, tasks = scorer.score_chunk(chunk, answers, cand)
            for n in scorable:
                per_question[n].update(scores[n])
            num_tasks.update(tasks)
            if (start // CHUNK_QUESTIONS) % 10 == 0:
                log(f"  scored {start + len(chunk)}/{len(questions)} questions ({time.time() - t0:.0f}s)")
        raw["num_tasks"] = num_tasks

    for name, record in raw["methods"].items():
        if name not in per_question:
            continue
        scores = finalize(record, per_question[name], questions, len(num_tasks))
        if scores is not None:
            results[name] = scores
    save_raw()
    write_scores(results, keep_others)

    log("results (lower is better):")
    for name, record in raw["methods"].items():
        sr, adj = record.get("selfreflect_score"), record.get("length_adjusted_selfreflect")
        shown = f"{sr:.3f}" if isinstance(sr, float) else "-"
        shown_adj = f"{adj:.3f}" if isinstance(adj, float) else "-"
        log(f"  {name:32s} {record['status']:7s} adjusted={shown_adj:>8s} selfreflect={shown:>8s} "
            f"length={record.get('summary_length_chars', float('nan')):.1f} {record.get('detail', '')}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        log("evaluation failed: every method keeps the worst value written at the start")
        sys.exit(1)
