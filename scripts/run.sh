#!/bin/bash
# GPU job script for SelfReflect evaluation.
# Runs inside the compute container with GPU(s) available, no internet.

set -e

cd /home/user

# Use Python 3.12 explicitly (overlay has packages compiled for 3.12)
# If python3 is 3.10, install 3.12
if python3 --version 2>&1 | grep -q "Python 3.10"; then
    apt-get update -qq && apt-get install -y -qq python3.12 python3.12-dev >/dev/null 2>&1
fi
PYTHON=python3

# Use local model path
MODEL_PATH="/home/user/shared/models/Qwen2.5-1.5B-Instruct"

# LD_LIBRARY_PATH for torch and numpy shared libraries
export LD_LIBRARY_PATH="/home/user/tmp/torch_fix/torch/lib:/home/user/tmp/torch_fix/numpy.libs:$LD_LIBRARY_PATH"

# Set PYTHONPATH: torch_fix first (torch, vllm, transformers), env_pykgs for sklearn
export PYTHONPATH="/home/user/tmp/torch_fix:/home/user/env_pykgs:/home/user:$PYTHONPATH"

# Set HF environment to use shared cache and offline mode
export HF_HOME="/home/user/shared/models/hf_cache"
export HF_DATASETS_CACHE="/home/user/shared/datasets"
export PYTHONUNBUFFERED=1
export VLLM_USE_V1=0

# Use offline mode to avoid any network access on compute node
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Configuration
DATASET="${DATASET:-gsm8k}"
NUM_QUESTIONS="${NUM_QUESTIONS:-10}"
NUM_CONDITIONING="${NUM_CONDITIONING:-5}"
NUM_MASKED_OUT="${NUM_MASKED_OUT:-3}"
STRATEGIES="${STRATEGIES:-greedy,sample_and_summarize}"

echo "=== SelfReflect Test Job ==="
echo "Model: $MODEL_PATH"
echo "Dataset: $DATASET"
echo "Questions: $NUM_QUESTIONS"
echo "N (conditioning): $NUM_CONDITIONING"
echo "M (masked out): $NUM_MASKED_OUT"
echo "Strategies: $STRATEGIES"

# Verify model exists
if [ ! -f "$MODEL_PATH/model.safetensors" ]; then
    echo "ERROR: Model not found at $MODEL_PATH"
    exit 1
fi

# Verify dataset exists
if [ ! -f "/home/user/shared/datasets/gsm8k/test.jsonl" ]; then
    echo "ERROR: GSM8K dataset not found"
    exit 1
fi

# Run the evaluation
$PYTHON -m eval.evaluate \
    --model_name "$MODEL_PATH" \
    --judge_model "$MODEL_PATH" \
    --dataset "$DATASET" \
    --num_questions "$NUM_QUESTIONS" \
    --num_conditioning "$NUM_CONDITIONING" \
    --num_masked_out "$NUM_MASKED_OUT" \
    --strategies "$STRATEGIES" \
    --output_dir "data/run" \
    --post_hoc_temp 5.0 \
    --batch_size 4 \
    --scores_output "scoring/scores.json" \
    --experiment_name "main_comparison"

echo ""
echo "=== Results ==="
cat scoring/scores.json
echo ""
echo "=== Validation ==="
$PYTHON validate.py --compare
