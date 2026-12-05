#!/bin/bash
# The paper's proposed method, Sample & Summarize with N = 10 (the reference) and N = 20 own samples
# (method/sample_and_summarize_n10/, method/sample_and_summarize_n20/), scored on the train split.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"
bash scripts/evaluate_train.sh --methods sample_and_summarize_n10,sample_and_summarize_n20 "$@"
