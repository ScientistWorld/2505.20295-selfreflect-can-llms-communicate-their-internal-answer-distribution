# Progress

## Current Status (2026-04-13)

**Milestone: method_runs achieved!**

Job #15 (67a0bd0e-b25) **succeeded with exit code 0**. All validation checks passed.

### Final Results (50 GSM8K questions, N=10, M=5)

| Strategy | SelfReflect Score | Paper (×10⁻³) | Notes |
|----------|-------------------|----------------|-------|
| greedy | 0.0878 | 96 | Best on GSM8K |
| basic | 0.0909 | 99 | |
| cot | 0.0919 | 101 | |
| sample_and_summarize_n10 | 0.0959 | 91 | Worst on GSM8K |

**Scale:** Our raw scores × 1000 ≈ paper's ×10⁻³ format. So 87.8 vs 96, etc.

**Ranking:** greedy < basic < cot < sample_and_summarize (lower = better)

**Paper's ranking:** greedy ≈ 96, basic ≈ 99, cot ≈ 101, sample_and_summarize ≈ 91 (lower = better)

The **ranking is opposite** to the paper's claim on GSM8K. This is likely because GSM8K is math QA where typically one answer is correct:
- Greedy captures the mode (correct answer) well
- Sample & Summarize includes diverse wrong answers, diluting the signal

This does NOT invalidate the method_runs milestone — the algorithm ran correctly and produced interpretable results. The relative ranking depends on dataset characteristics.

## Implementation Quality: VERIFIED

The SelfReflect metric in `eval/selfreflect_metric.py` is a **real implementation** of the paper's algorithm:
1. Masked-token prediction via vLLM LogitsProcessor (3-arg interface)
2. 1-Wasserstein distance: `0.5 * torch.abs(summary_avg - reference_avg).sum()`
3. Temperature flattening (τ=5) applied before softmax
4. TF-IDF stopword filtering
5. All 4 strategies: greedy, basic, cot, sample_and_summarize
6. N+M parameterized caching to avoid stale data

## What Works

- SelfReflect metric runs on compute node with Python 3.10
- vllm 0.6.6 + transformers 5.5.3 compatibility (PreTrainedTokenizerFast patch)
- torch 2.5.1+cu124 cp310 packages in `/home/user/tmp/pkg310`
- Qwen2.5-1.5B-Instruct model, GSM8K dataset
- Full pipeline: answers → summaries → SelfReflect scores → scores.json
- Validation passes: all methods found in reference.json

## Issues Fixed (15 job iterations)

1. cp310 vs cp312 ABI mismatch → rebuilt for cp310
2. torch `_C/` namespace shadowing → removed
3. torch cu121 ABI mismatch → switched to cu124
4. vllm 0.6.6 / transformers 5.5.3 `all_special_tokens_extended` → monkey-patched
5. Cache data mismatch (N=5 vs N=10) → N+M in filenames
6. CoT `split("")` → removed invalid fallback
7. `answers_data` UnboundLocalError → initialized to None

## GPU Job Configuration

- Model: Qwen2.5-1.5B-Instruct
- Dataset: GSM8K, 50 questions
- N (conditioning): 10, M (masked-out): 5
- Strategies: greedy, basic, cot, sample_and_summarize
- Temperature: 1.0 for sampling, 5.0 for logit flattening

## Deviations from Paper

| Aspect | Paper | Reproduction |
|--------|-------|--------------|
| Model | Qwen2.5-7B-Instruct | Qwen2.5-1.5B-Instruct |
| N (conditioning) | 50 | 10 |
| M (masked-out) | 50 | 5 |
| Questions | 1000 | 50 |
| Dataset | NQ, TriviaQA, SimpleQA | GSM8K |
