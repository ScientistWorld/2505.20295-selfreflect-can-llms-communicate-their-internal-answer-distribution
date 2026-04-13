#!/bin/bash
set -euo pipefail

uv pip install --system \
  "vllm==0.9.0" \
  "transformers==4.51.3" \
  "ray[data]==2.46.0" \
  "datasets>=3.6.0" \
  "torch" \
  "numpy" \
  "scikit-learn" \
  "tqdm" \
  "wandb" \
  "python-dotenv" \
  "pynvml"
