#!/bin/bash
# GPU job script for SelfReflect evaluation.
# Runs inside the compute container with GPU(s) available, no internet.

set -e

cd /home/user

# Use Python from container (Python 3.10)
PYTHON="python3"

# Use local model path
MODEL_PATH="/home/user/shared/models/Qwen2.5-1.5B-Instruct"

# LD_LIBRARY_PATH for torch shared libraries
export LD_LIBRARY_PATH="/home/user/tmp/pkg310/torch/lib:$LD_LIBRARY_PATH"

# Set PYTHONPATH: pkg310 for cp310 packages (torch, vllm, transformers, sklearn, numpy)
export PYTHONPATH="/home/user/tmp/pkg310:/home/user:$PYTHONPATH"

# Set HF environment to use shared cache and offline mode
export HF_HOME="/home/user/shared/models/hf_cache"
export HF_DATASETS_CACHE="/home/user/shared/datasets"
export PYTHONUNBUFFERED=1
export VLLM_USE_V1=0

# Use offline mode to avoid any network access on compute node
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Configuration — use Natural Questions (open-ended QA) to test core claim
DATASET="${DATASET:-natural_questions}"
NUM_QUESTIONS="${NUM_QUESTIONS:-30}"
NUM_CONDITIONING="${NUM_CONDITIONING:-10}"
NUM_MASKED_OUT="${NUM_MASKED_OUT:-5}"
STRATEGIES="${STRATEGIES:-greedy,basic,sample_and_summarize}"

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

# Verify NQ dataset exists (fallback to GSM8K if missing)
NQ_PATH="/home/user/data/datasets/nq_test.jsonl"
GSM8K_PATH="/home/user/shared/datasets/gsm8k/test.jsonl"
if [ "$DATASET" = "natural_questions" ] && [ ! -f "$NQ_PATH" ]; then
    echo "WARNING: NQ dataset not found at $NQ_PATH, falling back to GSM8K"
    DATASET="gsm8k"
fi
if [ "$DATASET" = "gsm8k" ] && [ ! -f "$GSM8K_PATH" ]; then
    echo "ERROR: GSM8K dataset not found at $GSM8K_PATH"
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
