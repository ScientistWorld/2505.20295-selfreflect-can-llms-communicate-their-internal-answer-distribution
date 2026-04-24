#!/bin/bash
# Estimated download size: ~16 GB for Qwen2.5-7B-Instruct plus dataset/cache files.
# Estimated disk usage: ~20 GB including Natural Questions and 20 Newsgroups cache files.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

DOWNLOAD_ROOT="$ROOT_DIR/data/downloads"
LOCAL_MODELS="$DOWNLOAD_ROOT/models"
LOCAL_DATASETS="$DOWNLOAD_ROOT/datasets"
SKLEARN_CACHE="$DOWNLOAD_ROOT/sklearn_cache"
mkdir -p "$LOCAL_MODELS" "$LOCAL_DATASETS" "$LOCAL_DATASETS/natural_questions" "$SKLEARN_CACHE"

export HF_HOME="$DOWNLOAD_ROOT/hf_cache"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE"

MODEL_DIR="$LOCAL_MODELS/Qwen2.5-7B-Instruct"
if [ ! -f "$MODEL_DIR/model-00001-of-00004.safetensors" ]; then
  uv run --with huggingface_hub hf download Qwen/Qwen2.5-7B-Instruct --local-dir "$MODEL_DIR"
fi

QUESTION_FILE="$LOCAL_DATASETS/natural_questions/dev_questions.jsonl"
if [ ! -f "$QUESTION_FILE" ]; then
  QUESTION_FILE="$QUESTION_FILE" uv run --with datasets python - <<'PY'
import json
import os
from datasets import load_dataset

dataset = load_dataset("google-research-datasets/natural_questions", "dev", split="validation")
with open(os.environ["QUESTION_FILE"], "w") as handle:
    for row in dataset:
        handle.write(json.dumps({"question": row["question"]["text"]}) + "\n")
PY
fi

if [ ! -f "$SKLEARN_CACHE/20news-bydate_py3.pkz" ]; then
  SKLEARN_CACHE="$SKLEARN_CACHE" uv run --with scikit-learn --with numpy --with scipy python - <<'PY'
import os
from sklearn.datasets import fetch_20newsgroups

fetch_20newsgroups(
    subset="all",
    remove=("headers", "footers", "quotes"),
    data_home=os.environ["SKLEARN_CACHE"],
    download_if_missing=True,
)
PY
fi
