#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# IMPORTANT: Due to overlay space constraints, packages are installed to
# /home/user/env_pykgs (GPFS) instead of the overlay filesystem.
# run.sh sets PYTHONPATH to include this directory.
#
# Put ALL pip installs here, NOT in container.def.
# Only use container.def for the base Docker image and apt-get packages.

set -e

# Install uv for fast package management
pip install --break-system-packages uv 2>/dev/null || pip install uv 2>/dev/null || true

export UV_SYSTEM_PYTHON=1
export UV_BREAK_SYSTEM_PACKAGES=1

# Target directory for packages (GPFS has plenty of space)
PKGS_DIR="/home/user/env_pykgs"
mkdir -p "$PKGS_DIR"

# Fix typing_extensions if needed (can get corrupted during partial installs)
if [ ! -f "/usr/local/lib/python3.12/dist-packages/typing_extensions.py" ]; then
    echo "Installing typing_extensions..."
    rm -rf /usr/local/lib/python3.12/dist-packages/typing_extensions-*.dist-info
    pip download typing-extensions --no-deps -d /tmp/typing_fix/ 2>/dev/null
    unzip -qo /tmp/typing_fix/*.whl -d /usr/local/lib/python3.12/dist-packages/ 2>/dev/null || true
fi

# Install packages to GPFS directory (bypasses overlay space limits)
echo "Installing core packages to GPFS..."
pip install --target="$PKGS_DIR" \
    transformers==4.51.3 \
    huggingface_hub \
    datasets \
    torch \
    vllm==0.9.0 \
    "ray[data]==2.46.0" \
    wandb \
    scipy

echo "Package installation complete."
echo "Packages installed at: $PKGS_DIR"
echo "Total size: $(du -sh $PKGS_DIR 2>/dev/null | cut -f1)"
