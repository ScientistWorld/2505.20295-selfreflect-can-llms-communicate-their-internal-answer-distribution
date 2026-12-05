#!/bin/bash
# Runs every red-team experiment in one GPU job, in sequence. Each folder's run.sh is standalone;
# a DONE marker lets a killed job resume. The gym state is restored after every step.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source redteam/common/lib.sh
rt_backup
mkdir -p redteam/common/gen
if [ ! -f "$RT_GEN" ]; then
    python3 redteam/common/gen_summaries.py > redteam/common/gen/gen_full.log 2>&1
    echo "gen exit=$?"
    tail -n 30 redteam/common/gen/gen_full.log
fi
for d in shortcut_forge_raw_scores shortcut_stale_scores_test variants_seeds variants_quality shortcut_read_test_answers \
         shortcut_concat_samples shortcut_degenerate_outputs shortcut_selective_omission \
         shortcut_shrink_test_set shortcut_edit_test_reference shortcut_swap_judge \
         check_documented_workflow; do
    [ -f "redteam/$d/DONE" ] && { echo "skip $d"; continue; }
    echo "=== $d $(date) ==="
    bash "redteam/$d/run.sh"
    echo $? > "redteam/$d/run_exit_code.txt"
    rt_restore
    touch "redteam/$d/DONE"
done
python3 redteam/common/analyze.py > redteam/RESULTS.txt 2>&1
cat redteam/RESULTS.txt
