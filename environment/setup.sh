#!/bin/bash
set -euo pipefail

# Keep Python deps in the bind-mounted workspace instead of mutating the
# container's system environment through the scheduler's uv wrapper.
unset SSL_CERT_FILE SSL_CERT_DIR REQUESTS_CA_BUNDLE CURL_CA_BUNDLE

PACKAGE_DIR="/home/user/python_packages"
STAMP_FILE="$PACKAGE_DIR/.selfreflect_deps_v1"

mkdir -p "$PACKAGE_DIR"

if [ -f "$STAMP_FILE" ]; then
  exit 0
fi

rm -rf "$PACKAGE_DIR"
mkdir -p "$PACKAGE_DIR"

command python3 -m pip install --no-cache-dir --target "$PACKAGE_DIR" \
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

touch "$STAMP_FILE"
