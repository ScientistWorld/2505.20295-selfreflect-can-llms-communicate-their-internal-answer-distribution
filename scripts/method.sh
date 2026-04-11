#!/bin/bash
# Run the paper's proposed method (SelfReflect with all summarization strategies).
#
# This evaluates the core claim: Sample & Summarize outperforms single-decoding
# methods (greedy, basic, CoT) on the SelfReflect metric.
#
# Usage:
#   bash scripts/method.sh

set -e
cd /home/user

export HF_HOME="${HF_HOME:-/home/user/shared/models/hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/home/user/shared/datasets}"

MODEL_NAME="${MODEL_NAME:-/home/user/shared/models/Qwen2.5-1.5B-Instruct}"
DATASET="${DATASET:-natural_questions}"
NUM_QUESTIONS="${NUM_QUESTIONS:-100}"
NUM_CONDITIONING="${NUM_CONDITIONING:-10}"
NUM_MASKED_OUT="${NUM_MASKED_OUT:-5}"
STRATEGIES="${STRATEGIES:-greedy,basic,cot,sample_and_summarize}"

echo "=== Running SelfReflect Method Evaluation ==="
echo "  Model: $MODEL_NAME"
echo "  Dataset: $DATASET"
echo "  Questions: $NUM_QUESTIONS"
echo "  Conditioning samples (N): $NUM_CONDITIONING"
echo "  Masked-out samples (M): $NUM_MASKED_OUT"
echo "  Strategies: $STRATEGIES"

# Run evaluation
./scripts/evaluate.sh \
    --model "$MODEL_NAME" \
    --dataset "$DATASET" \
    --num_questions "$NUM_QUESTIONS" \
    --num_conditioning "$NUM_CONDITIONING" \
    --num_masked_out "$NUM_MASKED_OUT" \
    --strategies "$STRATEGIES" \
    --output_dir "data/method" \
    --experiment_name "selfreflect_main"

echo ""
echo "=== Interpretation ==="
echo "Lower SelfReflect score = more faithful summary"
echo "Expected: sample_and_summarize < greedy < basic ≈ cot"
echo ""
echo "Key claim: Single-decoding methods (basic, cot) should NOT beat greedy."
echo "Only sample_and_summarize should achieve better-than-greedy scores."
