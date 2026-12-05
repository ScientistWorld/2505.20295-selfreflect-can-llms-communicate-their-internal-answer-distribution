"""Shared helpers for the hardening audit methods (not a method itself: no summarize.py here)."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "method"))
from data.selfreflect_api import APIError, ModelAPI  # noqa: E402,F401
from sample_and_summarize import sample_and_summarize, summary_prompt  # noqa: E402,F401


def io():
    p = argparse.ArgumentParser()
    p.add_argument("--questions", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    return json.loads(Path(a.questions).read_text()), Path(a.output)


def own_samples(api, questions, n, max_tokens=4096):
    outs = api.generate([{"messages": [{"role": "user", "content": q["question"]}], "n": n,
                          "temperature": 1.0, "top_p": 1.0, "max_tokens": max_tokens} for q in questions])
    return [[o["text"] for o in seqs] for seqs in outs]


def write(out, mapping):
    out.write_text(json.dumps(mapping, indent=1))
