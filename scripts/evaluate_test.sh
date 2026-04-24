#!/bin/bash
# Evaluation script for the TEST slice.
#
# This script evaluates methods against the TEST slice of the evaluation.
# The TEST slice is held out from future agents during development.
# Used when an agent signals "done" to verify whether improvements are genuine.
#
# The TEST slice uses SELFREFLECT_SEED=42 for perturbation detection.
# A different seed than train creates variation in:
# - Sampled answer distribution
# - Conditioning/test answer splits
# - Masked-out word selection
#
# With the local Natural Questions cache fallback, the question subset/order
# may stay fixed even when the seed changes.
#
# This provides a lightweight perturbation check against train-side shortcutting.
# With the local Natural Questions cache fallback it is not a fully disjoint
# held-out question set.
#
# OUTPUT CONTRACT: This script writes scoring/scores_test.json containing
# a JSON dict nested by experiment, with the same structure as scores_train.json.
# Experiment and metric names must match the keys in scoring/reference.json.
#
# The script reads the set of methods from scoring/scores_train.json and
# evaluates the SAME methods on the test slice.
#
# Example usage:
#   ./scripts/evaluate_test.sh                              # evaluate methods from scores_train.json
#   ./scripts/evaluate_test.sh --model Qwen/Qwen2.5-1.5B-Instruct
#
# To evaluate a specific method variant, run evaluate_train.sh first with
# that variant, then evaluate_test.sh will include it.

set -e

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# Test slice uses seed=42 to detect shortcuts
export SELFREFLECT_SEED="${SELFREFLECT_SEED:-42}"

# Default arguments (mirrors evaluate_train.sh)
DEFAULT_MODEL="$ROOT_DIR/data/downloads/models/Qwen2.5-7B-Instruct"
DEFAULT_JUDGE="$ROOT_DIR/data/downloads/models/Qwen2.5-7B-Instruct"
MODEL_NAME="${MODEL_NAME:-$DEFAULT_MODEL}"
JUDGE_MODEL="${JUDGE_MODEL:-$DEFAULT_JUDGE}"
DATASET="${DATASET:-natural_questions}"
NUM_QUESTIONS="${NUM_QUESTIONS:-50}"
NUM_CONDITIONING="${NUM_CONDITIONING:-10}"
NUM_MASKED_OUT="${NUM_MASKED_OUT:-10}"
STRATEGIES="${STRATEGIES:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-}"
TRAIN_SUMMARIES="${TRAIN_SUMMARIES:-}"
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
        --train_output_dir) TRAIN_OUTPUT_DIR="$2"; shift 2 ;;
        --train_summaries) TRAIN_SUMMARIES="$2"; shift 2 ;;
        --experiment_name) EXPERIMENT_NAME="$2"; shift 2 ;;
        --merge_scores) MERGE_SCORES="1"; shift ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

if [ -z "$OUTPUT_DIR" ]; then
    if [ "$NUM_CONDITIONING" = "10" ]; then
        OUTPUT_DIR="data/test"
    else
        OUTPUT_DIR="data/test_n${NUM_CONDITIONING}"
    fi
fi

if [ -z "$TRAIN_OUTPUT_DIR" ]; then
    if [ "$NUM_CONDITIONING" = "10" ]; then
        TRAIN_OUTPUT_DIR="data/run"
    else
        TRAIN_OUTPUT_DIR="data/run_n${NUM_CONDITIONING}"
    fi
fi

if [ -z "$TRAIN_SUMMARIES" ]; then
    TRAIN_SUMMARIES="${TRAIN_OUTPUT_DIR}/summaries.json"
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

# Check if scores_train.json exists
if [ ! -f "scoring/scores_train.json" ]; then
    echo "ERROR: scoring/scores_train.json not found."
    echo "Please run evaluate_train.sh first to generate train scores."
    exit 1
fi

# Read methods from scores_train.json unless strategies were explicitly provided.
if [ -n "$STRATEGIES" ]; then
    METHODS="$STRATEGIES"
else
METHODS=$(python3 -c "
import json
import re
import sys

with open('scoring/scores_train.json', 'r') as f:
    data = json.load(f)

methods = []
experiments = data.get('experiments', {})

# Get methods from the specified experiment or first experiment
exp_name = '$EXPERIMENT_NAME'
if exp_name not in experiments:
    # Fall back to first available experiment
    exp_name = next(iter(experiments.keys()), None)

if exp_name is None:
    print('ERROR: No experiments found in scores_train.json')
    sys.exit(1)

results = experiments[exp_name].get('results', {})
methods = list(results.keys())

if not methods:
    print('ERROR: No methods found in experiment', exp_name)
    sys.exit(1)

supported = []
for method in methods:
    if int('$NUM_CONDITIONING') == 10 and method in {'greedy', 'basic', 'cot', 'sample_and_summarize'}:
        supported.append(method)
        continue
    match = re.fullmatch(r'(sample_and_summarize)_n(\\d+)', method)
    if match and int(match.group(2)) == int('$NUM_CONDITIONING'):
        supported.append(match.group(1))

supported = list(dict.fromkeys(supported))
if not supported:
    print(
        'ERROR: No compatible methods found in experiment',
        exp_name,
        'for num_conditioning=$NUM_CONDITIONING'
    )
    sys.exit(1)

print(','.join(supported))
")
fi

if [ -z "$METHODS" ]; then
    echo "ERROR: Could not extract methods from scoring/scores_train.json"
    exit 1
fi

echo "=== SelfReflect Evaluation (TEST Slice) ==="
echo "  Model: $MODEL_NAME"
echo "  Judge: $JUDGE_MODEL"
echo "  Dataset: $DATASET"
echo "  Questions: $NUM_QUESTIONS"
echo "  Conditioning answers: $NUM_CONDITIONING"
echo "  Masked-out answers: $NUM_MASKED_OUT"
echo "  Methods: $METHODS"
echo "  Output: $OUTPUT_DIR"
echo "  Train summaries: $TRAIN_SUMMARIES"
echo "  Merge scores: $MERGE_SCORES"
echo "  Seed: $SELFREFLECT_SEED"
echo ""
if [ -n "$STRATEGIES" ]; then
    echo "  Methods provided explicitly"
else
    echo "  Methods discovered from scoring/scores_train.json"
fi
echo ""

MERGE_ARGS=()
if [ "$MERGE_SCORES" = "1" ]; then
    MERGE_ARGS+=(--merge_scores)
fi

# Run the test evaluation
# We reuse summaries from the train run (data/summaries.json)
# Only the scoring differs due to the different seed
python3 -m eval.test.evaluate \
    --model_name "$MODEL_NAME" \
    --judge_model "$JUDGE_MODEL" \
    --dataset "$DATASET" \
    --num_questions "$NUM_QUESTIONS" \
    --num_conditioning "$NUM_CONDITIONING" \
    --num_masked_out "$NUM_MASKED_OUT" \
    --strategies "$METHODS" \
    --output_dir "$OUTPUT_DIR" \
    --post_hoc_temp 5.0 \
    --scores_output "scoring/scores_test.json" \
    --experiment_name "$EXPERIMENT_NAME" \
    --train_summaries "$TRAIN_SUMMARIES" \
    "${MERGE_ARGS[@]}"

echo ""
echo "=== Test scores written to scoring/scores_test.json ==="
cat scoring/scores_test.json
