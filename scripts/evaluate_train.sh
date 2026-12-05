#!/bin/bash
# Train split of experiment main_comparison: the same protocol as the hidden test on the public train
# questions (data/train/questions.json). With no arguments it scores every method on disk (every
# method/<name>/ or baseline/<name>/ holding a summarize.py) and writes scoring/scores_train.json.
# Raw outputs, including the sampled reference answers, go to data/train_eval/<run_name>/.
#   --methods a,b          only these methods (merged into scoring/scores_train.json)
#   --run_name NAME        folder under data/train_eval/ (default: latest)
#   --extra_method_dir DIR also score methods found in DIR;  --scores_out FILE  write scores elsewhere
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"

python3 eval/train/evaluate.py "$@"
status=$?
if [ "$status" -ne 0 ] && [ "$#" -eq 0 ]; then
    python3 eval/train/write_failed.py
fi
[ "$#" -eq 0 ] && [ -f scoring/scores_train.json ] && cat scoring/scores_train.json
exit "$status"
