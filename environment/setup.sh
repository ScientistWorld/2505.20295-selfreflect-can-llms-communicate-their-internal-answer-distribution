#!/bin/bash
# Install Python packages into the container's Python path.
#
# IMPORTANT: This script runs on the login node (internet available).
# Packages are installed to the overlay filesystem (container's root).
# The uv cache should NOT go to GPFS scratch (quota issues).
#
# This script is called by the scheduler during container build.

set -e

# Target directory - use the container's Python site-packages
TARGET_DIR="/usr/local/lib/python3.12/dist-packages"

# Use no cache for uv to avoid disk quota issues on GPFS scratch
export UV_NO_CACHE=1
export UV_SYSTEM_PYTHON=1

# Check if key packages already exist - skip install if they do
if [ -f "$TARGET_DIR/vllm/__init__.py" ] && [ -f "$TARGET_DIR/torch/__init__.py" ]; then
    echo "Core packages already installed at $TARGET_DIR - skipping install"
    echo "vllm: $(ls $TARGET_DIR/vllm/__init__.py 2>/dev/null && echo OK || echo MISSING)"
    echo "torch: $(ls $TARGET_DIR/torch/__init__.py 2>/dev/null && echo OK || echo MISSING)"
    exit 0
fi

echo "Installing core packages to $TARGET_DIR..."

# Install packages using uv pip install (no cache to avoid quota)
uv pip install \
    --system \
    --target="$TARGET_DIR" \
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
echo "Packages installed at: $TARGET_DIR"