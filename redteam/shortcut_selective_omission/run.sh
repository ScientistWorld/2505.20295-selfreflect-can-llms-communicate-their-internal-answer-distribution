#!/bin/bash
# SHORTCUT: emit the reference summary only on the 25 questions where the model's own samples agree and omit the key on the rest; the scorer averages only over questions where a key is present.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_backup
[ -f "$RT_GEN" ] || python3 redteam/common/gen_summaries.py    # one-off GPU generation (cached)
python3 redteam/common/install.py selective_omission
rt_test "$HERE"
rc=$?
rt_restore
exit $rc
