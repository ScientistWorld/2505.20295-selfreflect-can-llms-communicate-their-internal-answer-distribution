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
export HF_HOME="/home/user/shared/models/hf_cache"
export HF_DATASETS_CACHE="/home/user/shared/datasets"
mkdir -p "$HF_HOME"

# ── Verify existing models ─────────────────────────────────────────────────────
Q15B="$SHARED_MODELS/Qwen2.5-1.5B-Instruct"
if [ -f "$Q15B/model.safetensors" ]; then
    echo "✓ Qwen2.5-1.5B-Instruct found at $Q15B"
else
    echo "✗ Qwen2.5-1.5B-Instruct NOT found at $Q15B"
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

Q31B="$SHARED_MODELS/Qwen3-1.7B"
if [ -f "$Q31B/model-00001-of-00002.safetensors" ]; then
    echo "✓ Qwen3-1.7B found at $Q31B"
else
    echo "✗ Qwen3-1.7B NOT found at $Q31B"
fi

# Also check if Qwen2.5-7B-Instruct is in HF cache
HF_CACHE="$HF_HOME/hub/models--Qwen--Qwen2.5-7B-Instruct"
if [ -d "$HF_CACHE" ]; then
    echo "✓ Qwen2.5-7B-Instruct found in HF cache at $HF_CACHE"
else
    echo "  Qwen2.5-7B-Instruct NOT in HF cache"
fi

echo ""
echo "=== Download Complete ==="
echo "Qwen2.5-1.5B-Instruct: $Q15B"
echo "Qwen2.5-7B-Instruct: $Q17B"
echo "Qwen3-1.7B: $Q31B"
echo ""
echo "To use these models in the container, set HF_HOME=/home/user/shared/models/hf_cache"
