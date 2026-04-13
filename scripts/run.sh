#!/bin/bash
set -euo pipefail

cd /home/user

export HF_HOME="/home/user/data/hf_cache"
export HF_DATASETS_CACHE="/home/user/data/hf_cache/datasets"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline
export PYTHONUNBUFFERED=1
export VLLM_USE_V1=0
export SELFREFLECT_MAX_GPU_CONCURRENCY="${SELFREFLECT_MAX_GPU_CONCURRENCY:-1}"
export SCIKIT_LEARN_DATA="${SCIKIT_LEARN_DATA:-/home/user/data/sklearn_cache}"
export SELFREFLECT_SKLEARN_DATA_HOME="${SELFREFLECT_SKLEARN_DATA_HOME:-$SCIKIT_LEARN_DATA}"

MODEL_PATH="${MODEL_PATH:-/home/user/data/models/Qwen2.5-7B-Instruct}"
JUDGE_MODEL_PATH="${JUDGE_MODEL_PATH:-$MODEL_PATH}"
DATASET="${DATASET:-natural_questions}"
NUM_QUESTIONS="${NUM_QUESTIONS:-50}"
NUM_CONDITIONING="${NUM_CONDITIONING:-10}"
NUM_MASKED_OUT="${NUM_MASKED_OUT:-10}"
STRATEGIES="${STRATEGIES:-greedy,basic,cot,sample_and_summarize}"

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
    --output_dir "data/run" \
    --experiment_name "main_comparison"

python3 validate.py --compare
