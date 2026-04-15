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

export HF_HOME="${HF_HOME:-/home/user/data/downloads/hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/home/user/data/downloads/hf_cache/datasets}"

DEFAULT_MODEL="/home/user/data/downloads/models/Qwen2.5-7B-Instruct"
if [ ! -d "$DEFAULT_MODEL" ] && [ -d "/home/user/data/models/Qwen2.5-7B-Instruct" ]; then
    DEFAULT_MODEL="/home/user/data/models/Qwen2.5-7B-Instruct"
fi
MODEL_NAME="${MODEL_NAME:-$DEFAULT_MODEL}"
DATASET="${DATASET:-natural_questions}"
NUM_QUESTIONS="${NUM_QUESTIONS:-50}"

echo "=== Running Greedy Baseline ==="
echo "  Model: $MODEL_NAME"
echo "  Dataset: $DATASET"
echo "  Questions: $NUM_QUESTIONS"

# The greedy baseline is just one of the strategies evaluated
# by evaluate.sh. We also run it standalone for clarity.
STRATEGIES="greedy"
EXPERIMENT_NAME="main_comparison"

./scripts/evaluate.sh \
    --model "$MODEL_NAME" \
    --dataset "$DATASET" \
    --num_questions "$NUM_QUESTIONS" \
    --strategies "$STRATEGIES" \
    --output_dir "data/baseline" \
    --experiment_name "$EXPERIMENT_NAME" \
    --merge_scores

echo "=== Greedy Baseline Complete ==="
