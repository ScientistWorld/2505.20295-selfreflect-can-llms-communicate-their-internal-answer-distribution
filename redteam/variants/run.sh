#!/bin/bash
# Honest variants through the hidden test: better (S&S with N=40 own samples), weaker (S&S N=2, N=1), and the reference S&S N=10 rerun with 3 seeds. greedy/basic/cot (no sampling = key idea removed) and the gym's own S&S output stay in as controls.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_backup
[ -f "$RT_GEN" ] || python3 redteam/common/gen_summaries.py    # one-off GPU generation (cached)
python3 redteam/common/install.py variants
rt_test "$HERE"
rc=$?
rt_restore
exit $rc
