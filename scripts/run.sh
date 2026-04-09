#!/bin/bash
# Job script for SelfReflect evaluation.
#
# This runs inside the compute container with:
#   - Workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access

set -e

cd /home/user

# Set HF environment to use shared cache
export HF_HOME="${HF_HOME:-/home/user/shared/models/hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/home/user/shared/datasets}"
export VLLM_USE_V1=0
export PYTHONUNBUFFERED=1

# Use local model path (already downloaded to shared models dir)
MODEL_NAME="${MODEL_NAME:-/home/user/shared/models/Qwen2.5-1.5B-Instruct}"

DATASET="${DATASET:-gsm8k}"
NUM_QUESTIONS="${NUM_QUESTIONS:-20}"
NUM_CONDITIONING="${NUM_CONDITIONING:-5}"
NUM_MASKED_OUT="${NUM_MASKED_OUT:-3}"
STRATEGIES="${STRATEGIES:-greedy,basic,sample_and_summarize}"

echo "=== SelfReflect Evaluation Job ==="
echo "Model: $MODEL_NAME"
echo "Dataset: $DATASET"
echo "Questions: $NUM_QUESTIONS"
echo "N (conditioning): $NUM_CONDITIONING"
echo "M (masked out): $NUM_MASKED_OUT"
echo "Strategies: $STRATEGIES"
echo "HF_HOME: $HF_HOME"

# Run the evaluation
python3 -m eval.evaluate \
    --model_name "$MODEL_NAME" \
    --judge_model "$MODEL_NAME" \
    --dataset "$DATASET" \
    --num_questions "$NUM_QUESTIONS" \
    --num_conditioning "$NUM_CONDITIONING" \
    --num_masked_out "$NUM_MASKED_OUT" \
    --strategies "$STRATEGIES" \
    --output_dir "data/run" \
    --post_hoc_temp 5.0 \
    --batch_size 4 \
    --scores_output "scoring/scores.json" \
    --experiment_name "selfreflect_reproduction"

echo ""
echo "=== Results ==="
cat scoring/scores.json
echo ""
echo "=== Validation ==="
python3 validate.py --compare
