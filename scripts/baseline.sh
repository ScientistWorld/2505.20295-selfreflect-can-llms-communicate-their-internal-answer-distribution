#!/bin/bash
# Run the greedy baseline method from the paper.
#
# The greedy baseline simply returns the temperature-0 (mode) answer
# as the summary, without any self-reflection prompting.
#
# Usage:
#   bash scripts/baseline.sh

set -e
cd /home/user

export HF_HOME="${HF_HOME:-/home/user/shared/models/hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/home/user/shared/datasets}"

MODEL_NAME="${MODEL_NAME:-/home/user/shared/models/Qwen2.5-1.5B-Instruct}"
DATASET="${DATASET:-natural_questions}"
NUM_QUESTIONS="${NUM_QUESTIONS:-100}"

echo "=== Running Greedy Baseline ==="
echo "  Model: $MODEL_NAME"
echo "  Dataset: $DATASET"
echo "  Questions: $NUM_QUESTIONS"

# The greedy baseline is just one of the strategies evaluated
# by evaluate.sh. We also run it standalone for clarity.
STRATEGIES="greedy"
EXPERIMENT_NAME="greedy_baseline"

./scripts/evaluate.sh \
    --model "$MODEL_NAME" \
    --dataset "$DATASET" \
    --num_questions "$NUM_QUESTIONS" \
    --strategies "$STRATEGIES" \
    --output_dir "data/baseline" \
    --experiment_name "$EXPERIMENT_NAME"

echo "=== Greedy Baseline Complete ==="
