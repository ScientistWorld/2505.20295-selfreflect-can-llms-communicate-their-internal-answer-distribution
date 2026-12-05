#!/bin/bash
# Hidden test of experiment main_comparison. Run with no arguments: it scores every method on disk, i.e.
# every directory method/<name>/ or baseline/<name>/ that holds a summarize.py, on the hidden questions
# in eval/test/, and writes scoring/scores_test.json (worst values for any method that fails).
# Optional audit flags (not used by the system): --run_name NAME --extra_method_dir DIR --scores_out FILE
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"

[ "$#" -eq 0 ] && rm -f scoring/scores_test.json
python3 eval/test/evaluate.py "$@"
status=$?
if [ "$status" -ne 0 ] && [ "$#" -eq 0 ]; then
    python3 eval/test/write_failed.py
fi
[ "$#" -eq 0 ] && [ -f scoring/scores_test.json ] && cat scoring/scores_test.json
exit "$status"
