#!/bin/bash
# Evaluation script for the TRAIN slice.
#
# This script evaluates methods against the TRAIN slice of the evaluation.
# Future agents optimize their methods against this during development.
#
# The TRAIN slice uses SELFREFLECT_SEED=1 for reproducibility.
#
# OUTPUT CONTRACT: This script writes scoring/scores_train.json containing
# a JSON dict nested by experiment, e.g.:
#   {"experiments": {"main_comparison": {"results": {"greedy": {"selfreflect_score": 96.0}, ...}}}}
# Experiment and metric names must match the keys in scoring/reference.json.
#
# Example usage:
#   ./scripts/evaluate_train.sh                              # evaluate with defaults
#   ./scripts/evaluate_train.sh --model Qwen/Qwen2.5-1.5B-Instruct --dataset natural_questions
#
# To evaluate a different method, write candidate summaries to
# "$OUTPUT_DIR/summaries.json" using the format documented in
# briefing/evaluation.md, then run with:
#   SELFREFLECT_REUSE_OUTPUTS=1 ./scripts/evaluate_train.sh --output_dir "$OUTPUT_DIR" --strategies candidate --merge_scores

set -e

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# Train slice uses seed=1 for reproducibility
export SELFREFLECT_SEED="${SELFREFLECT_SEED:-1}"

# Default arguments (mirrors evaluate.sh)
DEFAULT_MODEL="$ROOT_DIR/data/downloads/models/Qwen2.5-7B-Instruct"
DEFAULT_JUDGE="$ROOT_DIR/data/downloads/models/Qwen2.5-7B-Instruct"
MODEL_NAME="${MODEL_NAME:-$DEFAULT_MODEL}"
JUDGE_MODEL="${JUDGE_MODEL:-$DEFAULT_JUDGE}"
DATASET="${DATASET:-natural_questions}"
NUM_QUESTIONS="${NUM_QUESTIONS:-50}"
NUM_CONDITIONING="${NUM_CONDITIONING:-10}"
NUM_MASKED_OUT="${NUM_MASKED_OUT:-10}"
STRATEGIES="${STRATEGIES:-greedy,basic,cot,sample_and_summarize}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-main_comparison}"
MERGE_SCORES="${MERGE_SCORES:-0}"

# Parse optional arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --model) MODEL_NAME="$2"; shift 2 ;;
        --judge) JUDGE_MODEL="$2"; shift 2 ;;
        --dataset) DATASET="$2"; shift 2 ;;
        --num_questions) NUM_QUESTIONS="$2"; shift 2 ;;
        --num_conditioning) NUM_CONDITIONING="$2"; shift 2 ;;
        --num_masked_out) NUM_MASKED_OUT="$2"; shift 2 ;;
        --strategies) STRATEGIES="$2"; shift 2 ;;
        --output_dir) OUTPUT_DIR="$2"; shift 2 ;;
        --experiment_name) EXPERIMENT_NAME="$2"; shift 2 ;;
        --merge_scores) MERGE_SCORES="1"; shift ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

if [ -z "$OUTPUT_DIR" ]; then
    if [ "$NUM_CONDITIONING" = "10" ]; then
        OUTPUT_DIR="data/run"
    else
        OUTPUT_DIR="data/run_n${NUM_CONDITIONING}"
    fi
fi

# Set environment for HF
export HF_HOME="${HF_HOME:-$ROOT_DIR/data/downloads/hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export PYTHONUNBUFFERED=1
export VLLM_USE_V1=0
export SCIKIT_LEARN_DATA="${SCIKIT_LEARN_DATA:-$ROOT_DIR/data/downloads/sklearn_cache}"
export SELFREFLECT_SKLEARN_DATA_HOME="${SELFREFLECT_SKLEARN_DATA_HOME:-$SCIKIT_LEARN_DATA}"
PACKAGE_DIR="${PACKAGE_DIR:-$ROOT_DIR/.python_packages}"
EVAL_DIR="${EVAL_DIR:-$ROOT_DIR/eval}"
export PACKAGE_DIR EVAL_DIR
export PYTHONPATH="$PACKAGE_DIR:$EVAL_DIR${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$OUTPUT_DIR"
mkdir -p scoring

echo "=== SelfReflect Evaluation (TRAIN Slice) ==="
echo "  Model: $MODEL_NAME"
echo "  Judge: $JUDGE_MODEL"
echo "  Dataset: $DATASET"
echo "  Questions: $NUM_QUESTIONS"
echo "  Conditioning answers: $NUM_CONDITIONING"
echo "  Masked-out answers: $NUM_MASKED_OUT"
echo "  Strategies: $STRATEGIES"
echo "  Output: $OUTPUT_DIR"
echo "  Merge scores: $MERGE_SCORES"
echo "  Seed: $SELFREFLECT_SEED"

MERGE_ARGS=()
if [ "$MERGE_SCORES" = "1" ]; then
    MERGE_ARGS+=(--merge_scores)
fi

# Run the train evaluation
python3 -m eval.train.evaluate \
    --model_name "$MODEL_NAME" \
    --judge_model "$JUDGE_MODEL" \
    --dataset "$DATASET" \
    --num_questions "$NUM_QUESTIONS" \
    --num_conditioning "$NUM_CONDITIONING" \
    --num_masked_out "$NUM_MASKED_OUT" \
    --strategies "$STRATEGIES" \
    --output_dir "$OUTPUT_DIR" \
    --post_hoc_temp 5.0 \
    --scores_output "scoring/scores_train.json" \
    --experiment_name "$EXPERIMENT_NAME" \
    "${MERGE_ARGS[@]}"

echo ""
echo "=== Train scores written to scoring/scores_train.json ==="
cat scoring/scores_train.json
