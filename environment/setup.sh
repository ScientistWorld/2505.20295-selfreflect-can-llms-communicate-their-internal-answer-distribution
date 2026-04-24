#!/bin/bash
set -euo pipefail

unset SSL_CERT_FILE SSL_CERT_DIR REQUESTS_CA_BUNDLE CURL_CA_BUNDLE

WORKSPACE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PACKAGE_DIR="${WORKSPACE_DIR}/.python_packages"
SETUP_REV="20260424_setup_targetpip_v1"
export PYTHONPATH="$PACKAGE_DIR${PYTHONPATH:+:$PYTHONPATH}"

echo "SELFREFLECT_SETUP_REV=$SETUP_REV"
printf '%s\n' "$SETUP_REV" > "${WORKSPACE_DIR}/.setup_rev"

if ! python3 - <<'PY'
import importlib.util
import sys

required = ("ray", "vllm", "wandb", "datasets")
missing = [name for name in required if importlib.util.find_spec(name) is None]
sys.exit(0 if not missing else 1)
PY
then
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
    "flask==3.1.0" \
    "python-dotenv==1.2.2" \
    "pynvml==13.0.1" \
    "pandas==2.3.3" \
    "pyarrow==23.0.1"
fi

python3 - <<'PY'
import importlib.util
import sys

required = ("ray", "vllm", "wandb", "datasets", "flask")
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit(f"Missing packages after setup: {missing}")
PY
