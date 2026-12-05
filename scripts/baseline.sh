#!/bin/bash
# The paper's single-decoding methods, Greedy (the baseline), Basic and CoT (baseline/<name>/), scored on
# the train split.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"
bash scripts/evaluate_train.sh --methods greedy,basic,cot "$@"
