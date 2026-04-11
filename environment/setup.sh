#!/bin/bash
# Install Python packages into the GPFS directory for the SelfReflect environment.
#
# All packages are installed to /home/user/env_pykgs (GPFS with ample space).
# The container's overlay is not used for packages.
#
# IMPORTANT: This script runs on the login node (internet available).
# Packages here are used by compute jobs via PYTHONPATH.

set -e

# Target directory for packages (GPFS has plenty of space)
PKGS_DIR="/home/user/env_pykgs"
mkdir -p "$PKGS_DIR"

export UV_SYSTEM_PYTHON=1
export UV_BREAK_SYSTEM_PACKAGES=1

# Check if key packages already exist - skip install if they do
if [ -f "$PKGS_DIR/torch/__init__.py" ] && [ -f "$PKGS_DIR/vllm/__init__.py" ]; then
    echo "Core packages already installed at $PKGS_DIR - skipping install"
    echo "Total size: $(du -sh $PKGS_DIR 2>/dev/null | cut -f1)"
    exit 0
fi

echo "Installing core packages to GPFS at $PKGS_DIR..."

# Use uv pip install (correct subcommand)
uv pip install --target="$PKGS_DIR" \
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
echo "Packages installed at: $PKGS_DIR"
echo "Total size: $(du -sh $PKGS_DIR 2>/dev/null | cut -f1)"
