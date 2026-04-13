#!/bin/bash
# Estimated download size: ~16 GB for Qwen2.5-7B-Instruct plus dataset metadata/cache.
# Estimated disk usage: ~20 GB including the shared model copy and cached Natural Questions files.

set -euo pipefail

cd /home/user

LOCAL_MODELS="/home/user/data/models"
LOCAL_DATASETS="/home/user/data/datasets"
mkdir -p "$LOCAL_MODELS" "$LOCAL_DATASETS" "$LOCAL_DATASETS/natural_questions"

export HF_HOME="/home/user/data/hf_cache"
export HF_DATASETS_CACHE="/home/user/data/hf_cache/datasets"
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE"

MODEL_DIR="$LOCAL_MODELS/Qwen2.5-7B-Instruct"
if [ ! -f "$MODEL_DIR/model-00001-of-00004.safetensors" ]; then
  uv run --with huggingface_hub python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    local_dir="/home/user/data/models/Qwen2.5-7B-Instruct",
    local_dir_use_symlinks=False,
)
PY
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
    cp /home/user/data/datasets/nq_test.jsonl "$QUESTION_FILE"
  fi
fi

cat > "$LOCAL_DATASETS/natural_questions/download_nq_questions.sh" <<'EOF'
#!/bin/bash
set -euo pipefail
export HF_HOME="${HF_HOME:-/home/user/data/hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/home/user/data/hf_cache/datasets}"
uv run --with datasets python - <<'PY'
import json
from datasets import load_dataset

dataset = load_dataset("google-research-datasets/natural_questions", "dev", split="validation")
with open("/home/user/data/datasets/natural_questions/dev_questions.jsonl", "w") as handle:
    for row in dataset:
        handle.write(json.dumps({"question": row["question"]["text"]}) + "\n")
PY
EOF
chmod +x "$LOCAL_DATASETS/natural_questions/download_nq_questions.sh"
