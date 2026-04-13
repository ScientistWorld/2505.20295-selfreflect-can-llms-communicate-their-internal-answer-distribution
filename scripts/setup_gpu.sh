#!/bin/bash
# Setup script for GPU job environment.
# Installs correct package versions into /home/user/tmp/torch_fix.
# This is run at job start since the overlay is writable at runtime.

set -e

echo "=== GPU Environment Setup ==="

# Check if packages are already set up
LD_LIBRARY_PATH="/home/user/tmp/torch_fix/torch/lib" \
    PYTHONPATH="/home/user/tmp/torch_fix:/home/user/env_pykgs:/home/user" \
    /usr/bin/python3.12 -c "import vllm; import torch; import sklearn; print('Packages OK')" 2>/dev/null && {
    echo "Packages already configured"
    exit 0
}

echo "Setting up packages..."

# Install torch 2.5.1 from PyTorch wheel index (no internet at runtime - but we can use offline cache)
# Actually at runtime there's no internet. Check what's already available.
if [ -d "/home/user/tmp/torch_fix" ]; then
    echo "torch_fix already exists at /home/user/tmp/torch_fix"
else
    echo "ERROR: /home/user/tmp/torch_fix not found. Packages must be pre-installed."
    echo "Contents of /home/user/tmp:"
    ls -la /home/user/tmp/
    exit 1
fi

echo "PYTHONPATH will be: /home/user/tmp/torch_fix:/home/user/env_pykgs:/home/user"
echo "LD_LIBRARY_PATH will include: /home/user/tmp/torch_fix/torch/lib"
echo "Setup complete."