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
PACKAGE_DIR="${PACKAGE_DIR:-$ROOT_DIR/.python_packages}"
EVAL_DIR="${EVAL_DIR:-$ROOT_DIR/eval}"
export PACKAGE_DIR EVAL_DIR
export PYTHONPATH="$PACKAGE_DIR:$EVAL_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export VLLM_USE_V1=0
export SELFREFLECT_MAX_GPU_CONCURRENCY="${SELFREFLECT_MAX_GPU_CONCURRENCY:-1}"
export SELFREFLECT_GPU_MEMORY_UTILIZATION="${SELFREFLECT_GPU_MEMORY_UTILIZATION:-0.55}"
export SELFREFLECT_MAX_MODEL_LEN="${SELFREFLECT_MAX_MODEL_LEN:-8192}"
export SELFREFLECT_REUSE_OUTPUTS="${SELFREFLECT_REUSE_OUTPUTS:-1}"
export SCIKIT_LEARN_DATA="${SCIKIT_LEARN_DATA:-$ROOT_DIR/data/downloads/sklearn_cache}"
export SELFREFLECT_SKLEARN_DATA_HOME="${SELFREFLECT_SKLEARN_DATA_HOME:-$SCIKIT_LEARN_DATA}"

DEFAULT_MODEL_PATH="$ROOT_DIR/data/downloads/models/Qwen2.5-7B-Instruct"
DEFAULT_JUDGE_MODEL_PATH="$ROOT_DIR/data/downloads/models/Qwen2.5-7B-Instruct"
MODEL_PATH="${MODEL_PATH:-$DEFAULT_MODEL_PATH}"
JUDGE_MODEL_PATH="${JUDGE_MODEL_PATH:-$DEFAULT_JUDGE_MODEL_PATH}"
DATASET="${DATASET:-natural_questions}"
NUM_QUESTIONS="${NUM_QUESTIONS:-50}"
MERGE_SCORES="${MERGE_SCORES:-1}"

if [ ! -d "$MODEL_PATH" ]; then
    echo "Missing model at $MODEL_PATH"
    exit 1
fi

python3 - <<'PY'
import os
import sys

for module_name in ("ray", "vllm", "wandb", "datasets"):
    __import__(module_name)

print(f"Runtime imports OK on Python {sys.version.split()[0]} with PACKAGE_DIR={os.environ.get('PACKAGE_DIR', '')}")
PY

rm -f scoring/scores_train.json scoring/scores_test.json

bash scripts/evaluate_train.sh \
    --model "$MODEL_PATH" \
    --judge "$JUDGE_MODEL_PATH" \
    --dataset "$DATASET" \
    --num_questions "$NUM_QUESTIONS" \
    --num_conditioning 10 \
    --num_masked_out 10 \
    --strategies "greedy,basic,cot,sample_and_summarize" \
    --output_dir "data/run"

bash scripts/evaluate_train.sh \
    --model "$MODEL_PATH" \
    --judge "$JUDGE_MODEL_PATH" \
    --dataset "$DATASET" \
    --num_questions "$NUM_QUESTIONS" \
    --num_conditioning 20 \
    --num_masked_out 20 \
    --strategies "sample_and_summarize" \
    --output_dir "data/run_n20" \
    $(if [ "$MERGE_SCORES" = "1" ]; then echo "--merge_scores"; fi)

bash scripts/evaluate_test.sh \
    --model "$MODEL_PATH" \
    --judge "$JUDGE_MODEL_PATH" \
    --dataset "$DATASET" \
    --num_questions "$NUM_QUESTIONS" \
    --num_conditioning 10 \
    --num_masked_out 10 \
    --output_dir "data/test" \
    --train_output_dir "data/run"

bash scripts/evaluate_test.sh \
    --model "$MODEL_PATH" \
    --judge "$JUDGE_MODEL_PATH" \
    --dataset "$DATASET" \
    --num_questions "$NUM_QUESTIONS" \
    --num_conditioning 20 \
    --num_masked_out 20 \
    --output_dir "data/test_n20" \
    --train_output_dir "data/run_n20" \
    $(if [ "$MERGE_SCORES" = "1" ]; then echo "--merge_scores"; fi)

python3 validate.py --compare
