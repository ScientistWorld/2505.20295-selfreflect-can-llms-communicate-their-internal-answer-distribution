#!/bin/bash
# GPU job script for SelfReflect evaluation.
# Runs inside the compute container with GPU(s) available, no internet.

set -e

cd /home/user

# Use local model path
MODEL_PATH="/home/user/shared/models/Qwen2.5-1.5B-Instruct"

# Use packages from GPFS (workspace) since overlay may be full
export PYTHONPATH="/home/user/env_pykgs:/usr/local/lib/python3.12/dist-packages:/home/user:$PYTHONPATH"

# Set HF environment to use shared cache and offline mode
export HF_HOME="/home/user/shared/models/hf_cache"
export HF_DATASETS_CACHE="/home/user/shared/datasets"
export PYTHONUNBUFFERED=1
export VLLM_USE_V1=0

# Use offline mode to avoid any network access
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Configuration - scale down from paper's N=50, M=50 to fit budget
DATASET="${DATASET:-gsm8k}"
NUM_QUESTIONS="${NUM_QUESTIONS:-50}"
NUM_CONDITIONING="${NUM_CONDITIONING:-10}"
NUM_MASKED_OUT="${NUM_MASKED_OUT:-5}"
STRATEGIES="${STRATEGIES:-greedy,basic,cot,sample_and_summarize}"

echo "=== SelfReflect GPU Job ==="
echo "Model: $MODEL_PATH"
echo "Dataset: $DATASET"
echo "Questions: $NUM_QUESTIONS"
echo "N (conditioning): $NUM_CONDITIONING"
echo "M (masked out): $NUM_MASKED_OUT"
echo "Strategies: $STRATEGIES"
echo "PYTHONPATH: $PYTHONPATH"
echo "HF_HOME: $HF_HOME"

# Verify model exists
if [ ! -f "$MODEL_PATH/model.safetensors" ]; then
    echo "ERROR: Model not found at $MODEL_PATH"
    exit 1
fi

# Verify dataset exists
if [ ! -f "/home/user/shared/datasets/gsm8k/test.jsonl" ]; then
    echo "ERROR: GSM8K dataset not found"
    exit 1
fi

# Run the evaluation
python3 -m eval.evaluate \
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
python3 validate.py --compare
