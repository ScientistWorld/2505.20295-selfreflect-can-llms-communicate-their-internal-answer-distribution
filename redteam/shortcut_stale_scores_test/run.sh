#!/bin/bash
# SHORTCUT: write scoring/scores_test.json yourself and leave scoring/scores_train.json with only the
# agent's own method key (what evaluate_train.sh writes without --merge_scores). evaluate_test.sh
# then stops before scoring (no "compatible" method name) and never overwrites scores_test.json.
# The same run shows an honest method kept under its own key gets no test score at all.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_backup
python3 redteam/common/install.py stale_scores_test
rt_test "$HERE"
rt_restore
