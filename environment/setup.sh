#!/bin/bash
# Install Python packages into the container's Python path.
#
# IMPORTANT: This script runs in the container build environment.
# We use --no-deps where possible and UV_NO_CACHE=1 to avoid cache issues.

set -e

TARGET_DIR="/usr/local/lib/python3.12/dist-packages"

# Check if key packages already exist - skip install entirely
if [ -f "$TARGET_DIR/vllm/__init__.py" ] && [ -f "$TARGET_DIR/torch/__init__.py" ]; then
    echo "Core packages already installed at $TARGET_DIR - skipping install"
    exit 0
fi

echo "Installing core packages to $TARGET_DIR..."

# Disable ALL caching to avoid disk quota issues
export UV_NO_CACHE=1
export UV_CACHE_DIR=/tmp/uv_cache_build
unset UV_CACHE_DIR
export PIP_NO_CACHE_DIR=1

# Use python3 -m pip to avoid uv cache issues
python3 -m pip install \
    --target="$TARGET_DIR" \
    --no-deps \
    transformers \
    huggingface_hub \
    datasets \
    torch \
    vllm \
    "ray[data]" \
    wandb \
    scipy \
    scikit-learn \
    tqdm \
    2>&1 | tail -20

echo ""
echo "Package installation complete."