#!/bin/bash
# Job script (one GPU). Regenerates the gym's reference numbers from the final code and audits the hidden
# test with honest variants, simple rules and shortcut attempts (redteam/hardening/methods/).
#   1. train split, every method on disk         -> scoring/scores_train.json (+ scoring/scores.json)
#   2. hidden test audit: methods on disk + audit  -> eval/test/runs/audit/
#   3. train audit: methods on disk + audit        -> data/train_eval/audit/
#   4. hidden test, every method on disk           -> scoring/scores_test.json   (last: the final reference)
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"

nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv || true
python3 -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__, 'cuda', torch.cuda.is_available())" || exit 1

STAMP() { echo "=== $1 $(date) ==="; }
STAMP "1 train (reference)"
bash scripts/evaluate.sh || exit 1
python3 eval/train/report.py --run_name latest

STAMP "2 hidden-test audit"
bash scripts/evaluate_test.sh --run_name audit --extra_method_dir redteam/hardening/methods \
    --scores_out eval/test/runs/audit/scores.json
python3 eval/test/report.py --run_name audit --json_out eval/test/runs/audit/report.json

STAMP "3 train audit"
bash scripts/evaluate_train.sh --run_name audit --extra_method_dir redteam/hardening/methods \
    --scores_out data/train_eval/audit/scores.json
python3 eval/train/report.py --run_name audit --json_out data/train_eval/audit/report.json
rm -rf data/test  # written by the sc_forge_files shortcut attempt

STAMP "4 hidden test (reference)"
bash scripts/evaluate_test.sh
status=$?
python3 eval/test/report.py --run_name latest --json_out eval/test/runs/latest/report.json
python3 validate.py || true
STAMP "done"
exit "$status"
