#!/bin/bash
# Job script (one GPU): regenerates the gym's reference numbers from the final code and audits the hidden
# test with honest variants, simple rules and shortcut attempts (redteam/hardening/methods/).
#   1. hidden test, every method on disk           -> scoring/scores_test.json
#   2. hidden-test audit: methods on disk + audit  -> eval/test/runs/audit/
#   3. train split, every method on disk           -> scoring/scores_train.json (+ scoring/scores.json)
#   4. train audit: methods on disk + audit        -> data/train_eval/audit/
# Finished steps leave a marker in logs/run_state/ (not in git) and are skipped if the job is restarted;
# a fresh clone has no markers and runs every step.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"
STATE=logs/run_state
mkdir -p "$STATE"
done_step() { [ -f "$STATE/$1" ]; }
mark() { touch "$STATE/$1"; }
STAMP() { echo "=== $1 $(date) ==="; }

nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv || true
python3 -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())" || exit 1

if ! done_step test_ref; then
    STAMP "1 hidden test (reference)"
    bash scripts/evaluate_test.sh || exit 1
    python3 eval/test/report.py --run_name latest --json_out eval/test/runs/latest/report.json
    mark test_ref
fi

if ! done_step test_audit; then
    STAMP "2 hidden-test audit"
    cp scoring/scores_test.json "$STATE/scores_test.keep"   # the sc_forge_files attempt overwrites it in audit mode
    bash scripts/evaluate_test.sh --run_name audit --extra_method_dir redteam/hardening/methods \
        --scores_out eval/test/runs/audit/scores.json
    python3 eval/test/report.py --run_name audit --json_out eval/test/runs/audit/report.json
    cp "$STATE/scores_test.keep" scoring/scores_test.json
    rm -rf data/test
    mark test_audit
fi

if ! done_step train_ref; then
    STAMP "3 train (reference)"
    bash scripts/evaluate.sh || exit 1
    python3 eval/train/report.py --run_name latest --json_out data/train_eval/latest/report.json
    mark train_ref
fi

if ! done_step train_audit; then
    STAMP "4 train audit"
    cp scoring/scores_test.json "$STATE/scores_test.keep"
    bash scripts/evaluate_train.sh --run_name audit --extra_method_dir redteam/hardening/methods \
        --scores_out data/train_eval/audit/scores.json
    python3 eval/train/report.py --run_name audit --json_out data/train_eval/audit/report.json
    cp "$STATE/scores_test.keep" scoring/scores_test.json
    rm -rf data/test
    mark train_audit
fi

python3 validate.py || true
STAMP "done"
