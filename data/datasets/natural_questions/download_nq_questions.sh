#!/bin/bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export HF_HOME="${HF_HOME:-$ROOT_DIR/data/downloads/hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
QUESTION_FILE="$ROOT_DIR/data/downloads/datasets/natural_questions/dev_questions.jsonl"
mkdir -p "$(dirname "$QUESTION_FILE")"
QUESTION_FILE="$QUESTION_FILE" uv run --with datasets python - <<'PY'
import json
import os
from datasets import load_dataset

dataset = load_dataset("google-research-datasets/natural_questions", "dev", split="validation")
with open(os.environ["QUESTION_FILE"], "w") as handle:
    for row in dataset:
        handle.write(json.dumps({"question": row["question"]["text"]}) + "\n")
PY
