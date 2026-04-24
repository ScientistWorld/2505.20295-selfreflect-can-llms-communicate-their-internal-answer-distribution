#!/bin/bash
set -euo pipefail

unset SSL_CERT_FILE SSL_CERT_DIR REQUESTS_CA_BUNDLE CURL_CA_BUNDLE

STAMP_FILE="/home/user/.selfreflect_deps_v2_system"

if [ ! -f "$STAMP_FILE" ]; then
  uv pip install --system \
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
fi
