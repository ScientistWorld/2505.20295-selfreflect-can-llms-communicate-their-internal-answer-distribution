#!/bin/bash
# Standard evaluation entry point: the train split of main_comparison (see scripts/evaluate_train.sh for
# options). Writes scoring/scores_train.json and copies it to scoring/scores.json.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"

bash scripts/evaluate_train.sh "$@"
status=$?
[ -f scoring/scores_train.json ] && cp scoring/scores_train.json scoring/scores.json
exit "$status"
