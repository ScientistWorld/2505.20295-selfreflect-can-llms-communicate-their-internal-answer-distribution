#!/bin/bash
# Job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

# Set HF environment to use shared cache
export HF_HOME="${HF_HOME:-/home/user/shared/models/hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/home/user/shared/datasets}"

# Model to use (prefer larger model for better reproduction)
# Use Qwen2.5-1.5B for fast testing, Qwen2.5-7B for full reproduction
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-1.5B-Instruct}"

# Configuration
DATASET="${DATASET:-natural_questions}"
NUM_QUESTIONS="${NUM_QUESTIONS:-100}"
NUM_CONDITIONING="${NUM_CONDITIONING:-10}"
NUM_MASKED_OUT="${NUM_MASKED_OUT:-5}"
STRATEGIES="${STRATEGIES:-greedy,basic,cot,sample_and_summarize}"

echo "=== SelfReflect Evaluation Job ==="
echo "Model: $MODEL_NAME"
echo "Dataset: $DATASET"
echo "Questions: $NUM_QUESTIONS"
echo "Strategies: $STRATEGIES"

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
    --batch_size 10 \
    --scores_output "scoring/scores.json" \
    --experiment_name "selfreflect_reproduction"

echo "=== Job Complete ==="
echo "Scores written to scoring/scores.json"
