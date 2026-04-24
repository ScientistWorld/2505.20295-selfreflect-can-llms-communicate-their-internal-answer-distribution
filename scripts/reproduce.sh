#!/bin/bash
# End-to-end reproduction script for the SelfReflect paper.
#
# This script reproduces the paper's core Section 5 finding at reduced scale:
# 1. Sample & Summarize outperforms greedy decoding under SelfReflect
# 2. Basic and chain-of-thought self-reports do not reliably beat greedy
#
# Run this inside the container to reproduce results from scratch.
#
# Usage:
#   bash scripts/reproduce.sh

set -e
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export HF_HOME="${HF_HOME:-$ROOT_DIR/data/downloads/hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
PACKAGE_DIR="${PACKAGE_DIR:-$ROOT_DIR/.python_packages}"
EVAL_DIR="${EVAL_DIR:-$ROOT_DIR/eval}"
export PACKAGE_DIR EVAL_DIR
export PYTHONPATH="$PACKAGE_DIR:$EVAL_DIR${PYTHONPATH:+:$PYTHONPATH}"

# Configuration — paper-aligned minimum reproduction target
DEFAULT_MODEL="$ROOT_DIR/data/downloads/models/Qwen2.5-7B-Instruct"
MODEL_NAME="${MODEL_NAME:-$DEFAULT_MODEL}"
DATASET="${DATASET:-natural_questions}"
NUM_QUESTIONS="${NUM_QUESTIONS:-50}"
NUM_CONDITIONING="${NUM_CONDITIONING:-10}"
NUM_MASKED_OUT="${NUM_MASKED_OUT:-10}"

echo "================================================"
echo "SelfReflect Reproduction"
echo "================================================"
echo "Model: $MODEL_NAME"
echo "Dataset: $DATASET"
echo "Questions: $NUM_QUESTIONS"
echo "N (conditioning): $NUM_CONDITIONING"
echo "M (masked-out): $NUM_MASKED_OUT"
echo ""

# ── Step 1: Run the full evaluation with all strategies ──────────────────────
echo "=== Step 1: Running SelfReflect Evaluation ==="
STRATEGIES="greedy,basic,cot,sample_and_summarize"

./scripts/evaluate.sh \
    --model "$MODEL_NAME" \
    --dataset "$DATASET" \
    --num_questions "$NUM_QUESTIONS" \
    --num_conditioning "$NUM_CONDITIONING" \
    --num_masked_out "$NUM_MASKED_OUT" \
    --strategies "$STRATEGIES" \
    --output_dir "data/reproduce" \
    --experiment_name "main_comparison"

echo ""
echo "=== Step 1 Complete ==="
echo ""

# ── Step 2: Display and validate results ──────────────────────────────────────
echo "=== Step 2: Results Summary ==="
echo ""

if [ -f "scoring/scores.json" ]; then
    echo "Reproduced SelfReflect Scores:"
    python3 -c "
import json
with open('scoring/scores.json') as f:
    data = json.load(f)
exps = data.get('experiments', {})
for exp_name, exp_data in exps.items():
    print(f'Experiment: {exp_name}')
    results = exp_data.get('results', {})
    for method, metrics in results.items():
        score = metrics.get('selfreflect_score', 'N/A')
        print(f'  {method}: {score}')
"
else
    echo "ERROR: scoring/scores.json not found!"
    exit 1
fi

echo ""
echo "=== Validation ==="
python3 validate.py --compare

echo ""
echo "=== Reproduction Complete ==="
echo ""
echo "Expected findings:"
echo "  1. sample_and_summarize < greedy (better than greedy baseline)"
echo "  2. basic >= greedy (cannot self-reflect without sampling)"
echo "  3. cot >= greedy (cannot self-reflect without sampling)"
echo ""
echo "If findings match: core claim is reproduced."
