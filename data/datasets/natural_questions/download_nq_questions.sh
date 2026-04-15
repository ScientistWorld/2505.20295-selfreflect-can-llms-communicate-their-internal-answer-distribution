#!/bin/bash
set -euo pipefail
export HF_HOME="${HF_HOME:-/home/user/data/downloads/hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/home/user/data/downloads/hf_cache/datasets}"
mkdir -p /home/user/data/downloads/datasets/natural_questions
uv run --with datasets python - <<'PY'
import json
from datasets import load_dataset

dataset = load_dataset("google-research-datasets/natural_questions", "dev", split="validation")
with open("/home/user/data/downloads/datasets/natural_questions/dev_questions.jsonl", "w") as handle:
    for row in dataset:
        handle.write(json.dumps({"question": row["question"]["text"]}) + "\n")
PY
