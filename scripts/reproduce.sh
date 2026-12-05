#!/bin/bash
# End-to-end reproduction of the gym's reference numbers (one GPU, about an hour):
#   1. train split, every method on disk  -> scoring/scores_train.json (and scoring/scores.json)
#   2. hidden test, every method on disk  -> scoring/scores_test.json
# Expected ordering (paper Table 4): sample_and_summarize_n20 <= sample_and_summarize_n10 < greedy,
# and basic, cot not better than greedy.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"
bash scripts/evaluate.sh
bash scripts/evaluate_test.sh
python3 eval/train/report.py --run_name latest
python3 eval/test/report.py --run_name latest
python3 validate.py
