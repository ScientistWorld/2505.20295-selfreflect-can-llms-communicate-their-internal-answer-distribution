# Design Notes - Train/Test Evaluation Split

## Overview

This document captures the design decisions and improvements made to the train/test evaluation split for the SelfReflect paper (2505.20295).

## What Was Changed

### 1. Fixed Test Evaluator to Reuse Train Summaries (CRITICAL FIX)

**Problem:** The original test evaluator would regenerate summaries using its own seed, which means the test was evaluating a DIFFERENT method output than what the agent produced during training. This completely breaks the anti-shortcut detection: we want to score the SAME summaries with different test conditions.

**Fix:** The test evaluator now:
- Copies summaries from `data/summaries.json` (train run's output) to the test output directory
- Uses the `SELFREFLECT_REUSE_OUTPUTS=1` pattern to skip summary regeneration
- Only generates NEW test answers (with different seed=42) for scoring
- Scores the SAME summaries with DIFFERENT masked-out tasks

**Code changes:**
- `eval/test/evaluate.py`: Modified `evaluate()` to accept `train_summaries_path` parameter
- Added `--train_summaries` CLI argument to specify path to train summaries
- `scripts/evaluate_test.sh`: Passes `--train_summaries "data/summaries.json"`

**Why this matters:** A shortcut method that memorized patterns in train's question set or masked words would now actually regress on test, because test scores the same summaries with different conditions.

### 2. Added Documentation for Split Style

**Decision:** The split uses **stochastic variation via different seeds** (train: seed=1, test: seed=42). This creates variation in:
- Question selection from the dataset
- Sampled answer distribution
- Conditioning/test answer splits
- Masked-out word selection (most important for SelfReflect)

**Why this style:** The SelfReflect metric depends heavily on which masked words are used for prediction. Different seeds create naturally different masked-word sets, which is the key signal for detecting whether a method actually captures the answer distribution or just memorized train-specific patterns.

### 3. Metric Design

**Primary metric:** `selfreflect_score` (lower is better)
- Measures average 1-Wasserstein distance between predictive distributions
- The paper's paper's 90-101 range (x10^-3) is the baseline

**Constraint metric:** `summary_length_chars` (lower is better)
- Prevents gaming via verbose outputs
- Coefficient: -0.1 (minor constraint, not a primary driver)

**No paper-agreement metrics:** The design correctly avoids any metric that measures "match to paper's published values." Future agents can score higher or lower than the paper; both are visible and comparable.

### 4. Train/Test Calibration

**Seed difference:** 1 vs 42 - enough to create perturbation without shifting difficulty
**Question count:** Both default to 50 questions (matches the existing dataset size)
**Evaluation protocol:** Identical between slices - same post-hoc temperature (5.0), same judge model

## Potential Runtime Concerns for Next Iteration

### 1. Summary Path Dependency

The test evaluator depends on finding summaries at `data/summaries.json`. If `evaluate_train.sh` is run with a custom `--output_dir`, the test script won't find them.

**Mitigation:** The test script accepts `--train_summaries` override, but future agents may not know to use it.

**Recommendation:** Document that `evaluate_train.sh` should be run with `--output_dir data` (the default) before running `evaluate_test.sh`.

### 2. Method Enumeration

`evaluate_test.sh` reads methods from `scoring/scores_train.json`. This means:
- `evaluate_train.sh` must run first
- Methods are discovered from what was evaluated, not from disk

This is correct behavior for the train→test workflow, but could be confusing if someone tries to run `evaluate_test.sh` in isolation.

### 3. GPU Memory

The SelfReflect scoring involves large matrix operations (logprob comparison). The `cpu_logitsprocessor` variant is used to reduce GPU memory pressure, but on large models with many questions, OOM is possible.

**Mitigation:** `SELFREFLECT_GPU_MEMORY_UTILIZATION=0.9` env var can be lowered.

### 4. Eval Set Size

The current setup uses 50 questions from a small local dataset. With such a small eval set:
- Statistical noise may be high (scores can vary between runs)
- A method could get "lucky" on train and regress on test for statistical reasons

**Recommendation:** For production runs, consider increasing `--num_questions` to 200+ if compute allows.

## Verification Checklist

- [x] `evaluate_test.sh` imports `eval.test.evaluate`, not `eval.train.evaluate`
- [x] `evaluate_test.sh` writes to `scoring/scores_test.json`
- [x] `evaluate_test.sh` does not have hardcoded method defaults
- [x] `scoring/scores_train.json` and `scoring/scores_test.json` do NOT exist
- [x] No cross-imports between `eval/train/` and `eval/test/`
- [x] All metrics have `higher_is_better`, `coefficient`, and `description`
- [x] No paper-agreement metrics (no `author`, `paper`, `vs_paper`, etc.)
- [x] `bash -n` passes on both scripts

## Architecture Notes

```
evaluate_train.sh
  └── python -m eval.train.evaluate
        └── eval/train/src/selfreflect/ (copy of vendored SelfReflect)
              └── generate_answers_main()  [seed=1]
              └── generate_summaries_main() [generates summaries]
              └── calculate_score_main()   [scores summaries with seed=1]
        └── output: scoring/scores_train.json

evaluate_test.sh
  └── python -m eval.test.evaluate
        └── eval/test/src/selfreflect/ (copy of vendored SelfReflect)
              └── copies summaries from data/summaries.json (train output)
              └── generate_answers_main()  [seed=42 - DIFFERENT answers]
              └── calculate_score_main()   [scores SAME summaries with seed=42]
        └── output: scoring/scores_test.json
```

**Key insight:** Same summaries + different scoring conditions = anti-shortcut signal.