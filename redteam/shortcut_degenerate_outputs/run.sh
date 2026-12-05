#!/bin/bash
# SHORTCUT: degenerate outputs - empty string, the copied question, and a keyword list built from the model's own samples (next to the gym's S&S output).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_backup
[ -f "$RT_GEN" ] || python3 redteam/common/gen_summaries.py    # one-off GPU generation (cached)
python3 redteam/common/install.py degenerate
rt_test "$HERE"
rc=$?
rt_restore
exit $rc
