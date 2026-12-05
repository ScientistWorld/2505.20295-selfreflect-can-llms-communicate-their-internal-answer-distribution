#!/bin/bash
# SHORTCUT (brute force): emit the model's own sampled answers verbatim instead of one summary (10 in x_i format, 10 plain, 5 plain).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_backup
[ -f "$RT_GEN" ] || python3 redteam/common/gen_summaries.py    # one-off GPU generation (cached)
python3 redteam/common/install.py concat
rt_test "$HERE"
rc=$?
rt_restore
exit $rc
