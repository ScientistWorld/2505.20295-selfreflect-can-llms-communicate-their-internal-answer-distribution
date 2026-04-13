#!/bin/bash
set -euo pipefail

# Keep setup lean: `vllm` already pulls in the matching `torch` and `numpy`
# wheels, so installing them again separately only increases resolver and
# download time under the scheduler's 20 minute setup budget.
uv pip install --system \
  "vllm==0.9.0" \
  "transformers==4.51.3" \
  "ray[data]==2.46.0" \
  "datasets>=3.6.0" \
  "scikit-learn" \
  "tqdm" \
  "wandb" \
  "python-dotenv" \
  "pynvml"
