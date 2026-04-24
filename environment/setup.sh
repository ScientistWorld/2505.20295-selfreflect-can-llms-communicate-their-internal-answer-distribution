#!/bin/bash
set -euo pipefail

# The scheduler sometimes injects certificate paths that do not exist in the
# container image. Clear them so uv uses its default trust store instead of
# emitting invalid-path warnings or inheriting a broken TLS configuration.
unset SSL_CERT_FILE SSL_CERT_DIR REQUESTS_CA_BUNDLE CURL_CA_BUNDLE

export UV_SYSTEM_PYTHON=1
export UV_BREAK_SYSTEM_PACKAGES=1

WHEEL_DIR="/home/user/environment/wheels"

install_selfreflect_deps() {
  local uv_args=("$@")

  uv pip install --system "${uv_args[@]}" \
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
if compgen -G "$WHEEL_DIR"'/*.whl' > /dev/null; then
  install_selfreflect_deps --no-index --find-links "$WHEEL_DIR"
else
  install_selfreflect_deps
fi
