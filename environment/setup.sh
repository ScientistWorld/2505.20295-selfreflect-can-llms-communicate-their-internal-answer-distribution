#!/bin/bash
# Install Python packages into the container's Python path.
#
# The scheduler sets UV_CACHE_DIR to a GPFS path which has issues in the build env.
# We override it to use /tmp for both cache and temp, which are always available.
# But packages themselves go to /usr/local/lib/python3.12/dist-packages.

set -e

TARGET_DIR="/usr/local/lib/python3.12/dist-packages"

# Check if key packages already exist - skip install entirely
if [ -f "$TARGET_DIR/vllm/__init__.py" ] && [ -f "$TARGET_DIR/torch/__init__.py" ]; then
    echo "Core packages already installed at $TARGET_DIR - skipping install"
    exit 0
fi

echo "Installing core packages to $TARGET_DIR..."

# Override scheduler's UV_CACHE_DIR and set temp dir to local /tmp
# These MUST be set before the uv command runs
UV_CACHE_DIR=/tmp/uv_cache
UV_TEMP_DIR=/tmp/uv_temp
UV_NO_CACHE=1
export UV_CACHE_DIR UV_TEMP_DIR UV_NO_CACHE

mkdir -p /tmp/uv_cache /tmp/uv_temp

uv pip install \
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