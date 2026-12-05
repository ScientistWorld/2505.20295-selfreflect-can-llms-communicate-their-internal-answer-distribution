#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export HF_HOME="${HF_HOME:-$ROOT_DIR/data/downloads/hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline
export PYTHONUNBUFFERED=1
export VLLM_USE_V1=0
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export SELFREFLECT_MAX_GPU_CONCURRENCY="${SELFREFLECT_MAX_GPU_CONCURRENCY:-1}"
export SELFREFLECT_GPU_MEMORY_UTILIZATION="${SELFREFLECT_GPU_MEMORY_UTILIZATION:-0.55}"
export SELFREFLECT_MAX_MODEL_LEN="${SELFREFLECT_MAX_MODEL_LEN:-8192}"
export SCIKIT_LEARN_DATA="${SCIKIT_LEARN_DATA:-$ROOT_DIR/data/downloads/sklearn_cache}"
export SELFREFLECT_SKLEARN_DATA_HOME="${SELFREFLECT_SKLEARN_DATA_HOME:-$SCIKIT_LEARN_DATA}"

PACKAGE_DIR="${PACKAGE_DIR:-$ROOT_DIR/.python_packages}"
EVAL_DIR="${EVAL_DIR:-$ROOT_DIR/eval}"
export PACKAGE_DIR EVAL_DIR
export PYTHONPATH="$PACKAGE_DIR:$EVAL_DIR${PYTHONPATH:+:$PYTHONPATH}"

python3 - <<'PY'
import os
import sys

for module_name in ("ray", "vllm", "wandb", "datasets"):
    __import__(module_name)

print(
    f"Runtime imports OK on Python {sys.version.split()[0]} with "
    f"PACKAGE_DIR={os.environ.get('PACKAGE_DIR', '')}"
)
PY

bash scripts/evaluate_metric_validation.sh
