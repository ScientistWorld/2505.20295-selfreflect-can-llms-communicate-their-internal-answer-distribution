#!/bin/bash
set -euo pipefail

cd /home/user

export HF_HOME="${HF_HOME:-/home/user/data/downloads/hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/home/user/data/downloads/hf_cache/datasets}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export VLLM_USE_V1=0
export SELFREFLECT_MAX_GPU_CONCURRENCY="${SELFREFLECT_MAX_GPU_CONCURRENCY:-1}"
export SELFREFLECT_GPU_MEMORY_UTILIZATION="${SELFREFLECT_GPU_MEMORY_UTILIZATION:-0.55}"
export SELFREFLECT_MAX_MODEL_LEN="${SELFREFLECT_MAX_MODEL_LEN:-8192}"
export SELFREFLECT_REUSE_OUTPUTS="${SELFREFLECT_REUSE_OUTPUTS:-1}"
export SCIKIT_LEARN_DATA="${SCIKIT_LEARN_DATA:-/home/user/data/downloads/sklearn_cache}"
export SELFREFLECT_SKLEARN_DATA_HOME="${SELFREFLECT_SKLEARN_DATA_HOME:-$SCIKIT_LEARN_DATA}"

DEFAULT_MODEL_PATH="/home/user/data/downloads/models/Qwen2.5-7B-Instruct"
if [ ! -d "$DEFAULT_MODEL_PATH" ] && [ -d "/home/user/data/models/Qwen2.5-7B-Instruct" ]; then
    DEFAULT_MODEL_PATH="/home/user/data/models/Qwen2.5-7B-Instruct"
fi
MODEL_PATH="${MODEL_PATH:-$DEFAULT_MODEL_PATH}"
JUDGE_MODEL_PATH="${JUDGE_MODEL_PATH:-$MODEL_PATH}"
DATASET="${DATASET:-natural_questions}"
NUM_QUESTIONS="${NUM_QUESTIONS:-50}"
NUM_CONDITIONING="${NUM_CONDITIONING:-20}"
NUM_MASKED_OUT="${NUM_MASKED_OUT:-20}"
STRATEGIES="${STRATEGIES:-sample_and_summarize}"
OUTPUT_DIR="${OUTPUT_DIR:-data/run_n${NUM_CONDITIONING}}"
MERGE_SCORES="${MERGE_SCORES:-1}"

if [ ! -d "$MODEL_PATH" ]; then
    echo "Missing model at $MODEL_PATH"
    exit 1
fi

if [ "$NUM_CONDITIONING" != "$NUM_MASKED_OUT" ]; then
    echo "Official pipeline requires NUM_CONDITIONING == NUM_MASKED_OUT"
    exit 1
fi

bash scripts/evaluate.sh \
    --model "$MODEL_PATH" \
    --judge "$JUDGE_MODEL_PATH" \
    --dataset "$DATASET" \
    --num_questions "$NUM_QUESTIONS" \
    --num_conditioning "$NUM_CONDITIONING" \
    --num_masked_out "$NUM_MASKED_OUT" \
    --strategies "$STRATEGIES" \
    --output_dir "$OUTPUT_DIR" \
    --experiment_name "main_comparison" \
    $(if [ "$MERGE_SCORES" = "1" ]; then echo "--merge_scores"; fi)

python3 validate.py --compare
