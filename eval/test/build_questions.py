"""One-time builder for the train and hidden-test question lists (run by the gym author).

Reads the three public question sets that `scripts/download.sh` fetches into
`data/downloads/datasets/` (NQ-open validation, TriviaQA rc.nocontext validation, SimpleQA test --
the three datasets of the paper's Section 5) and draws disjoint question subsets:

    hidden test : TEST_PER_DATASET questions per dataset  -> eval/test/questions.json
    train       : TRAIN_PER_DATASET questions per dataset -> data/train/questions.json

This script lives in eval/test/ because it (with its seed) can regenerate the hidden test list.
Run once:
    uv run --with pandas --with pyarrow --with numpy python eval/test/build_questions.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "downloads" / "datasets"
SEED = 20261205
TEST_PER_DATASET = 100
TRAIN_PER_DATASET = 50
MAX_QUESTION_CHARS = 300


def format_question(text: str) -> str:
    # Same normalisation as the official SelfReflect loader.
    q = " ".join(str(text).strip().split())
    if not q.startswith("Question: "):
        q = "Question: " + q
    if not q.endswith("?"):
        q += "?"
    return q


def load_raw() -> dict[str, list[str]]:
    nq = pd.read_parquet(SRC / "nq_open" / "validation.parquet")["question"].tolist()
    tqa = pd.read_parquet(SRC / "trivia_qa" / "rc.nocontext.validation.parquet")["question"].tolist()
    sqa = pd.read_csv(SRC / "simple_qa" / "simple_qa_test_set.csv")["problem"].tolist()
    return {"nq_open": nq, "trivia_qa": tqa, "simple_qa": sqa}


def main() -> None:
    rng = np.random.default_rng(SEED)
    test, train = [], []
    for name, raw in load_raw().items():
        seen, pool = set(), []
        for text in raw:
            q = format_question(text)
            if len(q) > MAX_QUESTION_CHARS or q.lower() in seen:
                continue
            seen.add(q.lower())
            pool.append(q)
        order = rng.permutation(len(pool))
        picked = [pool[i] for i in order[: TEST_PER_DATASET + TRAIN_PER_DATASET]]
        for i, q in enumerate(picked[:TEST_PER_DATASET]):
            test.append({"id": f"test_{name}_{i:03d}", "dataset": name, "question": q})
        for i, q in enumerate(picked[TEST_PER_DATASET:]):
            train.append({"id": f"train_{name}_{i:03d}", "dataset": name, "question": q})
        print(f"{name}: pool={len(pool)} test={TEST_PER_DATASET} train={TRAIN_PER_DATASET}")

    assert not ({d["question"] for d in test} & {d["question"] for d in train})
    (ROOT / "eval" / "test" / "questions.json").write_text(json.dumps(test, indent=1) + "\n")
    out = ROOT / "data" / "train" / "questions.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(train, indent=1) + "\n")
    print(f"wrote {len(test)} test and {len(train)} train questions")


if __name__ == "__main__":
    main()
