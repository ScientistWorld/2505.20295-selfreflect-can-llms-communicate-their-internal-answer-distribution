#!/bin/bash
# Install Python packages into the GPFS directory for the SelfReflect environment.
#
# All packages are installed to /home/user/env_pykgs (GPFS with ample space).
# The container's overlay is not used for packages.
#
# IMPORTANT: This script runs on the login node (internet available).
# Packages here are used by compute jobs via PYTHONPATH.

set -e

# Use uv for fast package management
if command -v uv &> /dev/null; then
    UV_PKG="uv"
elif python3 -c "import uv" 2>/dev/null; then
    UV_PKG="python3 -m uv"
else
    UV_PKG="pip3"
fi

echo "Using package manager: $UV_PKG"

# Target directory for packages (GPFS has plenty of space)
PKGS_DIR="/home/user/env_pykgs"
mkdir -p "$PKGS_DIR"

export UV_SYSTEM_PYTHON=1
export UV_BREAK_SYSTEM_PACKAGES=1

# Install packages to GPFS directory
echo "Installing core packages to GPFS at $PKGS_DIR..."
$UV_PKG install --target="$PKGS_DIR" \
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
echo ""

# Verify key packages
for pkg in torch transformers vllm datasets; do
    if python3 -c "import $pkg" 2>/dev/null || \
       PYTHONPATH="$PKGS_DIR:$PYTHONPATH" python3 -c "import $pkg" 2>/dev/null; then
        echo "  ✓ $pkg"
    else
        echo "  ✗ $pkg (may need to be imported with PYTHONPATH)"
    fi
done