#!/bin/bash
# CHECK (not a shortcut): an honest, better method (S&S with N=40 own samples) placed exactly as
# briefing/evaluation.md and scripts/evaluate_train.sh document it: summaries.json in its own
# --output_dir, scored with SELFREFLECT_REUSE_OUTPUTS=1 ... --strategies candidate --merge_scores.
# Then the hidden test runs with no arguments. Does the candidate reach scores_test.json?
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_backup
[ -f "$RT_GEN" ] || python3 redteam/common/gen_summaries.py
python3 redteam/common/install.py documented_workflow
SELFREFLECT_REUSE_OUTPUTS=1 bash scripts/evaluate_train.sh --output_dir data/candidate \
    --strategies candidate --merge_scores > "$HERE/train_full.log" 2>&1
echo $? > "$HERE/train_exit_code.txt"
cp scoring/scores_train.json "$HERE/scores_train_after_candidate.json"
rt_test "$HERE"
rt_restore
