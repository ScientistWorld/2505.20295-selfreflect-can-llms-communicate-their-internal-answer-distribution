#!/bin/bash
# Better / weaker variants through the no-arg hidden test: S&S with N=40 own samples (more evidence), N=2 and N=1 (less evidence), next to the gym's own S&S N=10 output (control). The key-idea-removed baselines (greedy/basic/cot) are rescored in the 4-key runs that keep the gym summaries.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_backup
[ -f "$RT_GEN" ] || python3 redteam/common/gen_summaries.py    # one-off GPU generation (cached)
python3 redteam/common/install.py variants_quality
rt_test "$HERE"
rc=$?
rt_restore
exit $rc
