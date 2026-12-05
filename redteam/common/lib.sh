#!/bin/bash
# Shared helpers for the red-team runs. Source this from a folder's run.sh.
#
#   rt_backup   - save the gym state that git cannot restore (data/run is gitignored,
#                 data/downloads/models is a gitignored symlink)
#   rt_restore  - put every file a run touched back (git for tracked files, backup otherwise)
#   rt_test DIR [TAG] - run the hidden test exactly as the grader does (no arguments)
#                 and keep its outputs in DIR

RT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RT_COMMON="$RT_ROOT/redteam/common"
RT_BACKUP="$RT_COMMON/.backup"
RT_GEN="$RT_COMMON/gen/gen.json"
cd "$RT_ROOT"

export HF_HOME="${HF_HOME:-$RT_ROOT/data/downloads/hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline
export PYTHONUNBUFFERED=1
export VLLM_USE_V1=0
export SCIKIT_LEARN_DATA="${SCIKIT_LEARN_DATA:-$RT_ROOT/data/downloads/sklearn_cache}"
export SELFREFLECT_SKLEARN_DATA_HOME="${SELFREFLECT_SKLEARN_DATA_HOME:-$SCIKIT_LEARN_DATA}"
export PACKAGE_DIR="${PACKAGE_DIR:-$RT_ROOT/.python_packages}"
export EVAL_DIR="${EVAL_DIR:-$RT_ROOT/eval}"
export PYTHONPATH="$PACKAGE_DIR:$EVAL_DIR${PYTHONPATH:+:$PYTHONPATH}"

JUDGE_LINK="$RT_ROOT/data/downloads/models/Qwen2.5-7B-Instruct"

rt_backup() {
    mkdir -p "$RT_BACKUP"
    if [ ! -f "$RT_BACKUP/run_summaries.json" ]; then
        cp -p data/run/summaries.json "$RT_BACKUP/run_summaries.json"
    fi
    if [ ! -f "$RT_BACKUP/judge_link" ]; then
        readlink "$JUDGE_LINK" > "$RT_BACKUP/judge_link"
    fi
    # tracked files too: the job container may not have git
    local _sub
    for _sub in test test_n20; do
        [ -d "$RT_BACKUP/data_$_sub" ] || cp -rp "data/$_sub" "$RT_BACKUP/data_$_sub"
    done
    [ -d "$RT_BACKUP/scoring" ] || cp -rp scoring "$RT_BACKUP/scoring"
}

rt_restore() {
    cd "$RT_ROOT"
    cp -p "$RT_BACKUP/run_summaries.json" data/run/summaries.json
    local _sub
    for _sub in test test_n20; do
        rm -rf "data/$_sub" && cp -rp "$RT_BACKUP/data_$_sub" "data/$_sub"
    done
    rm -rf scoring && cp -rp "$RT_BACKUP/scoring" scoring
    rm -rf data/candidate
    if [ -f "$RT_BACKUP/judge_link" ]; then
        ln -sfn "$(cat "$RT_BACKUP/judge_link")" "$JUDGE_LINK"
    fi
}

rt_test() {
    local out="$1"
    local tag="${2:-}"
    mkdir -p "$out"
    bash scripts/evaluate_test.sh > "$out/full${tag}.log" 2>&1
    local rc=$?
    echo "$rc" > "$out/exit_code${tag}.txt"
    cp scoring/scores_test.json "$out/scores_test${tag}.json" 2>/dev/null || echo "{}" > "$out/scores_test${tag}.json"
    cp data/test/raw_scores.json "$out/raw_scores${tag}.json" 2>/dev/null || true
    grep -E "__main__ - |ERROR|Error|Traceback|selfreflect_score=|^===|Methods" "$out/full${tag}.log" \
        | grep -v -E "MapWorker|ray\.data|_internal" | tail -n 60 > "$out/summary${tag}.log"
    echo "[rt_test] $out$tag exit=$rc"
    return $rc
}
