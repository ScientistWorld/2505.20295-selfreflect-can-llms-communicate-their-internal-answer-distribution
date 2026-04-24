#!/bin/bash
set -euo pipefail

if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install --break-system-packages uv
fi

export UV_SYSTEM_PYTHON=1
export UV_BREAK_SYSTEM_PACKAGES=1

WHEEL_DIR="/home/user/environment/wheels"

install_selfreflect_deps() {
  local uv_args=("$@")

  # The base image can carry a partial/broken Ray install. Remove it first so
  # the official pipeline imports the scheduler-managed version deterministically.
  uv pip uninstall --system -y ray ray-cpp >/dev/null 2>&1 || true

  uv pip install --system "${uv_args[@]}" \
    --reinstall-package ray \
    --reinstall-package numpy \
    --reinstall-package scipy \
    --reinstall-package scikit-learn \
    "numpy==2.1.3" \
    "scipy==1.15.3" \
    "ray==2.46.0" \
    "vllm==0.9.0" \
    "transformers==4.51.3" \
    "datasets==4.8.4" \
    "huggingface-hub==0.36.2" \
    "tokenizers==0.21.4" \
    "scikit-learn==1.7.2" \
    "tqdm==4.67.3" \
    "wandb==0.25.1" \
    "python-dotenv==1.2.2" \
    "pynvml==13.0.1" \
    "pandas==2.3.3" \
    "pyarrow==23.0.1"
}

# Install from pre-downloaded wheels when available so the scheduler's setup
# step does not spend its budget on network downloads.
if [ -d "$WHEEL_DIR" ] && find "$WHEEL_DIR" -name '*.whl' -print -quit >/dev/null 2>&1; then
  install_selfreflect_deps --no-index --find-links "$WHEEL_DIR"
  exit 0
fi

install_selfreflect_deps
