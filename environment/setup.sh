#!/bin/bash
# Setup script - packages are already installed in the GPFS workspace.
#
# The packages (torch, vllm, transformers, etc.) were installed to
# /home/user/env_pykgs by a previous agent run. We just need to verify
# they exist and are accessible. No pip/uv install needed.

set -e

GPFS_PKGS="/home/user/env_pykgs"
TARGET="/usr/local/lib/python3.12/dist-packages"

echo "=== SelfReflect Setup ==="

# Check if GPFS packages exist
if [ -f "$GPFS_PKGS/vllm/__init__.py" ] && [ -f "$GPFS_PKGS/torch/__init__.py" ]; then
    echo "Packages found at $GPFS_PKGS"
    echo "  vllm: $(ls $GPFS_PKGS/vllm/__init__.py 2>/dev/null && echo OK || echo MISSING)"
    echo "  torch: $(ls $GPFS_PKGS/torch/__init__.py 2>/dev/null && echo OK || echo MISSING)"
    echo "  transformers: $(ls $GPFS_PKGS/transformers/__init__.py 2>/dev/null && echo OK || echo MISSING)"
    echo "Packages already installed - no action needed."
    exit 0
fi

echo "Packages not found at $GPFS_PKGS - attempting installation..."

# Override scheduler's UV env vars to avoid GPFS scratch issues
export UV_CACHE_DIR=/tmp/uv_cache
export UV_TEMP_DIR=/tmp/uv_temp
export UV_NO_CACHE=1
mkdir -p /tmp/uv_cache /tmp/uv_temp

# Try pip install as fallback
python3 -m pip install \
    --target="$TARGET" \
    --no-deps \
    transformers \
    huggingface_hub \
    datasets \
    torch \
    vllm \
    scipy \
    scikit-learn \
    tqdm \
    2>&1 | tail -20

echo "Setup complete."