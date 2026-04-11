#!/bin/bash
# Download all data and models needed for the SelfReflect reproduction.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Estimated total download size: ~6 GB (Qwen2.5-7B-Instruct model)
# Estimated disk usage after extraction: ~14 GB
#
# Models are downloaded to shared directories for reuse across papers.

set -e
cd "$(dirname "$0")"

echo "=== SelfReflect Download Script ==="

# Shared models directory
SHARED_MODELS="/home/user/shared/models"
mkdir -p "$SHARED_MODELS"

# Set HF environment for this download session
# NOTE: The scratch space (/scratch/gpfs/...) may be full.
# Use local data dir for any new downloads.
export HF_HOME="${HF_HOME:-/home/user/data/hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/home/user/data/datasets}"
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE"

# ── Verify existing models ─────────────────────────────────────────────────────
Q15B="$SHARED_MODELS/Qwen2.5-1.5B-Instruct"
if [ -f "$Q15B/model.safetensors" ]; then
    echo "✓ Qwen2.5-1.5B-Instruct found at $Q15B"
else
    echo "✗ Qwen2.5-1.5B-Instruct NOT found at $Q15B"
    echo "  Downloading Qwen2.5-1.5B-Instruct..."
    huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
        --local-dir "$Q15B" \
        --local-dir-use-symlinks False \
        2>&1 | tail -5
fi

Q17B="$SHARED_MODELS/Qwen2.5-7B-Instruct"
if [ -f "$Q17B/model.safetensors" ] || [ -f "$Q17B/model-00001-of-00004.safetensors" ]; then
    echo "✓ Qwen2.5-7B-Instruct found at $Q17B"
else
    echo "✗ Qwen2.5-7B-Instruct NOT found at $Q17B"
    echo "  Downloading Qwen2.5-7B-Instruct (this may take a while)..."
    huggingface-cli download Qwen/Qwen2.5-7B-Instruct \
        --local-dir "$Q17B" \
        --local-dir-use-symlinks False \
        2>&1 | tail -5
fi

Q17B_LOCAL="$HOME/Qwen3-1.7B"
Q3LOCAL="$SHARED_MODELS/Qwen3-1.7B"
if [ -f "$Q3LOCAL/model-00001-of-00002.safetensors" ]; then
    echo "✓ Qwen3-1.7B found at $Q3LOCAL"
else
    echo "✗ Qwen3-1.7B NOT found at $Q3LOCAL"
fi

echo ""
echo "=== Download Complete ==="
echo "Qwen2.5-1.5B-Instruct: $Q15B"
echo "Qwen2.5-7B-Instruct: $Q17B"
echo "Qwen3-1.7B: $Q3LOCAL"
echo ""
echo "To use these models in the container, set HF_HOME=$HF_HOME"
