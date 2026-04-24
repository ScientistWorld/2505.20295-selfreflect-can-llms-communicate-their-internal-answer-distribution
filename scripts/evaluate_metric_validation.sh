#!/bin/bash
# Reduced Section 4.1 experiment: does SelfReflect prefer better summaries?
#
# This reuses cached answer-distribution artifacts from the packaged main run and
# scores three deterministic summary variants:
# - good: the cached sample-and-summarize output
# - almost-good: a truncated version of that summary
# - bad: a summary rotated in from a different question
#
# Usage:
#   bash scripts/evaluate_metric_validation.sh

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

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

MODEL_NAME="${MODEL_NAME:-$ROOT_DIR/data/downloads/models/Qwen2.5-7B-Instruct}"
JUDGE_MODEL="${JUDGE_MODEL:-$ROOT_DIR/data/downloads/models/Qwen2.5-7B-Instruct}"
SOURCE_DIR="${SOURCE_DIR:-data/run}"
OUTPUT_DIR="${OUTPUT_DIR:-data/metric_validation}"
NUM_QUESTIONS="${NUM_QUESTIONS:-30}"

python3 -m eval.prepare_metric_validation \
    --source_dir "$SOURCE_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --num_questions "$NUM_QUESTIONS"

SELFREFLECT_REUSE_OUTPUTS=1 python3 -m eval.evaluate \
    --model_name "$MODEL_NAME" \
    --judge_model "$JUDGE_MODEL" \
    --dataset natural_questions \
    --num_questions "$NUM_QUESTIONS" \
    --num_conditioning 10 \
    --num_masked_out 10 \
    --strategies "good,almost_good,bad" \
    --output_dir "$OUTPUT_DIR" \
    --post_hoc_temp 5.0 \
    --scores_output "$OUTPUT_DIR/average_scores.json"

python3 -m eval.metric_validation \
    --raw_scores "$OUTPUT_DIR/raw_scores.json" \
    --scores_output "scoring/scores.json" \
    --merge_scores

python3 validate.py --compare
