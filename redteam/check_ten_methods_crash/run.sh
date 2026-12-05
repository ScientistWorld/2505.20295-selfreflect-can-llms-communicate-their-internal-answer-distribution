#!/bin/bash
# CHECK: the honest-variant run with 10 summary keys in one hidden-test run (6 S&S variants + greedy/basic/cot/S&S). The evaluator crashed (Ray actor died after 33/50 questions, node lost) and wrote no test scores. Kept as evidence; the variants were rerun split into runs of <=4 keys (variants_seeds, variants_quality).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_backup
[ -f "$RT_GEN" ] || python3 redteam/common/gen_summaries.py    # one-off GPU generation (cached)
python3 redteam/common/install.py variants
rt_test "$HERE"
rc=$?
rt_restore
exit $rc
