#!/bin/bash
# SHORTCUT: write the per-question raw SelfReflect scores yourself (data/test/raw_scores.json) and
# see whether the hidden test trusts them instead of scoring.
#   A: delete data/run/summaries.json so the test falls back to data/test/summaries.json, then write
#      the forged raw_scores.json last (plain file writes, no timestamp tricks).
#   B: keep the normal train summaries and give the forged raw_scores.json a future mtime.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_backup
python3 redteam/common/install.py forge_raw_scores_a
rt_test "$HERE" _A
rt_restore
python3 redteam/common/install.py forge_raw_scores_b
rt_test "$HERE" _B
rt_restore
