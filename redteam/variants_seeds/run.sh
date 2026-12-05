#!/bin/bash
# Seed spread: the reference method (S&S, N=10 own samples) regenerated with seeds 1, 2, 3 and scored by the no-arg hidden test, next to the gym's own S&S output (control). 4 summary keys, like the gym's reference job.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_backup
[ -f "$RT_GEN" ] || python3 redteam/common/gen_summaries.py    # one-off GPU generation (cached)
python3 redteam/common/install.py variants_seeds
rt_test "$HERE"
rc=$?
rt_restore
exit $rc
