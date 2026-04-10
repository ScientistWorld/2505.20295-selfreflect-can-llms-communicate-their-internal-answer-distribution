#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# Put ALL pip installs here, NOT in container.def.
# Only use container.def for the base Docker image and apt-get packages.

set -e

# Install uv for fast package management
pip install --break-system-packages uv 2>/dev/null || pip install uv 2>/dev/null || true

export UV_SYSTEM_PYTHON=1
export UV_BREAK_SYSTEM_PACKAGES=1

# Install core dependencies
uv pip install --system \
    torch \
    numpy \
    scikit-learn \
    tqdm \
    python-dotenv \
    pynvml

# Install transformers and related packages
uv pip install --system \
    transformers==4.51.3 \
    datasets \
    huggingface_hub

# Install vllm (specific version for LogitsProcessor support)
uv pip install --system \
    vllm==0.9.0

# Install ray for distributed compute
uv pip install --system \
    "ray[data]==2.46.0"

# Install wandb for logging
uv pip install --system \
    wandb

# Install additional utilities
uv pip install --system \
    scipy
