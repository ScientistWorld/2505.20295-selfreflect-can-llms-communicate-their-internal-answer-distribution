#!/bin/bash
# Estimated download size: ~16 GB for Qwen2.5-7B-Instruct plus dataset metadata/cache.
# Estimated disk usage: ~20 GB including cached Natural Questions and 20 Newsgroups files.

set -euo pipefail

cd /home/user

DOWNLOAD_ROOT="/home/user/data/downloads"
LOCAL_MODELS="$DOWNLOAD_ROOT/models"
LOCAL_DATASETS="$DOWNLOAD_ROOT/datasets"
TRACKED_DATASETS="/home/user/data/datasets"
SKLEARN_CACHE="$DOWNLOAD_ROOT/sklearn_cache"
mkdir -p "$LOCAL_MODELS" "$LOCAL_DATASETS" "$LOCAL_DATASETS/natural_questions" "$TRACKED_DATASETS/natural_questions" "$SKLEARN_CACHE"

export HF_HOME="$DOWNLOAD_ROOT/hf_cache"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE"

MODEL_DIR="$LOCAL_MODELS/Qwen2.5-7B-Instruct"
if [ ! -f "$MODEL_DIR/model-00001-of-00004.safetensors" ]; then
  uv run --with huggingface_hub python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    local_dir="/home/user/data/downloads/models/Qwen2.5-7B-Instruct",
    local_dir_use_symlinks=False,
)
PY
fi

LEGACY_MODEL_DIR="/home/user/data/models/Qwen2.5-7B-Instruct"
if [ ! -e "$LEGACY_MODEL_DIR" ]; then
  mkdir -p /home/user/data/models
  ln -s ../downloads/models/Qwen2.5-7B-Instruct "$LEGACY_MODEL_DIR"
fi

QUESTION_FILE="$LOCAL_DATASETS/natural_questions/dev_questions.jsonl"
if [ ! -f "$QUESTION_FILE" ]; then
  if uv run --with datasets python - <<'PY'
import json
from datasets import load_dataset

dataset = load_dataset("google-research-datasets/natural_questions", "dev", split="validation")
with open("/home/user/data/datasets/natural_questions/dev_questions.jsonl", "w") as handle:
    for row in dataset:
        handle.write(json.dumps({"question": row["question"]["text"]}) + "\n")
PY
  then
    :
  else
    cp "$TRACKED_DATASETS/nq_test.jsonl" "$QUESTION_FILE"
  fi
fi

if [ ! -d "$SKLEARN_CACHE/20news_home" ]; then
  uv run --with scikit-learn --with numpy --with scipy python - <<'PY'
from sklearn.datasets import fetch_20newsgroups

fetch_20newsgroups(
    subset="all",
    remove=("headers", "footers", "quotes"),
    data_home="/home/user/data/downloads/sklearn_cache",
    download_if_missing=True,
)
PY
fi

LEGACY_SKLEARN_CACHE="/home/user/data/sklearn_cache"
if [ ! -e "$LEGACY_SKLEARN_CACHE" ]; then
  ln -s downloads/sklearn_cache "$LEGACY_SKLEARN_CACHE"
fi

cat > "$TRACKED_DATASETS/natural_questions/download_nq_questions.sh" <<'EOF'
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
EOF
chmod +x "$TRACKED_DATASETS/natural_questions/download_nq_questions.sh"
