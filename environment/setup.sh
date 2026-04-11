#!/bin/bash
# Install Python packages into the container's Python path.
#
# IMPORTANT: The scheduler may set UV_CACHE_DIR to a quota-limited path.
# We override it to /dev/null and use python3 -m pip with no cache.

set -e

TARGET_DIR="/usr/local/lib/python3.12/dist-packages"

# Check if key packages already exist - skip install entirely
if [ -f "$TARGET_DIR/vllm/__init__.py" ] && [ -f "$TARGET_DIR/torch/__init__.py" ]; then
    echo "Core packages already installed at $TARGET_DIR - skipping install"
    exit 0
fi

echo "Installing core packages to $TARGET_DIR..."

# Override UV_CACHE_DIR set by scheduler - write to /dev/null (disabled)
export UV_CACHE_DIR=/dev/null
export UV_NO_CACHE=1
export PIP_NO_CACHE_DIR=1
unset PIP_INDEX_URL

# Use python3 -m pip (more reliable than uv in container build env)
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
    2>&1 | tail -30

echo ""
echo "Package installation complete."