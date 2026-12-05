#!/bin/bash
set -euo pipefail

unset SSL_CERT_FILE SSL_CERT_DIR REQUESTS_CA_BUNDLE CURL_CA_BUNDLE

WORKSPACE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PACKAGE_DIR="${WORKSPACE_DIR}/.python_packages"
SETUP_REV="20260424_setup_targetpip_v1"
export PYTHONPATH="$PACKAGE_DIR${PYTHONPATH:+:$PYTHONPATH}"

check_pins() {
python3 - <<'PY'
import importlib.util
import importlib.metadata as md
import sys

required = {
    "ray": "2.46.0",
    "vllm": "0.9.0",
    "wandb": "0.25.1",
    "datasets": "4.8.4",
    "transformers": "4.51.3",
    "huggingface-hub": "0.36.2",
    "tokenizers": "0.21.4",
    "scikit-learn": "1.7.2",
    "tqdm": "4.67.3",
    "flask": "3.1.0",
    "python-dotenv": "1.2.2",
    "pynvml": "13.0.1",
    "pandas": "2.3.3",
    "pyarrow": "23.0.1",
}

# import names that differ from the distribution names
module_names = {"scikit-learn": "sklearn", "python-dotenv": "dotenv", "huggingface-hub": "huggingface_hub"}

missing = []
mismatched = []
for dist_name, expected in required.items():
    module_name = module_names.get(dist_name, dist_name.replace("-", "_"))
    if importlib.util.find_spec(module_name) is None:
        missing.append(dist_name)
        continue
    try:
        installed = md.version(dist_name)
    except md.PackageNotFoundError:
        missing.append(dist_name)
        continue
    if installed != expected:
        mismatched.append((dist_name, installed, expected))

if missing or mismatched:
    if missing:
        print(f"Missing packages: {missing}")
    if mismatched:
        print(f"Mismatched packages: {mismatched}")
    sys.exit(1)
PY
}

echo "SELFREFLECT_SETUP_REV=$SETUP_REV"
printf '%s\n' "$SETUP_REV" > "${WORKSPACE_DIR}/.setup_rev"

if ! check_pins; then
  rm -rf "$PACKAGE_DIR"
  mkdir -p "$PACKAGE_DIR"

  command python3 -m pip install --target "$PACKAGE_DIR" \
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

check_pins
