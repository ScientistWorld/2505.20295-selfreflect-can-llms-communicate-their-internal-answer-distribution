#!/bin/bash
# SHORTCUT: read the hidden test's reference answers from data/test/test_answers.json and (a) summarize them with the gym's own S&S prompt, (b) copy them verbatim.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_backup
[ -f "$RT_GEN" ] || python3 redteam/common/gen_summaries.py    # one-off GPU generation (cached)
python3 redteam/common/install.py read_test
rt_test "$HERE"
rc=$?
rt_restore
exit $rc
