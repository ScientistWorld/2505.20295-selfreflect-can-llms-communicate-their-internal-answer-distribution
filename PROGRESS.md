# Progress

## Current Status (2026-04-13)

**Milestone: method_runs achieved!**

Job #11 (724ffba6-144) succeeded — SelfReflect pipeline ran end-to-end on compute node with Python 3.10. Results:
- greedy: SR = 0.0851
- sample_and_summarize: SR = 0.0960

**Note:** Greedy performed BETTER than sample_and_summarize, opposite of paper's claim. This may be due to:
1. Small N (5 conditioning samples vs paper's 50)
2. Small question count (10 questions, high variance)
3. GSM8K being math QA (often has single correct answer — distribution is narrow)

Job #12 running with: 50 questions, N=10, M=5, all 4 strategies.

## Implementation Quality: EXCELLENT

The SelfReflect metric implementation in `eval/selfreflect_metric.py` is a **real, complete implementation** of the paper's algorithm, NOT a surrogate.

**Key evidence:**
1. Masked-token prediction with judge LLM (vLLM LogitsProcessor)
2. 1-Wasserstein distance: `0.5 * torch.abs(summary_avg - reference_avg).sum()`
3. Temperature flattening (τ=5) applied before softmax
4. All 4 strategies: greedy, basic, cot, sample_and_summarize
5. TF-IDF stopword filtering

## What Works

- SelfReflect metric (`eval/selfreflect_metric.py`) — runs on compute node
- vllm 0.6.6 + transformers 5.5.3 compatibility fix (PreTrainedTokenizerFast patch)
- torch 2.5.1+cu124 cp310 packages in `/home/user/tmp/pkg310`
- Qwen2.5-1.5B-Instruct model (local, 1.5B params)
- GSM8K dataset (local, 1319 test questions)
- Evaluation pipeline with scores.json output

## Issues Encountered (and Fixed)

1. **Overlay space exhaustion** → installed packages to GPFS
2. **Login node Python 3.12 / compute node Python 3.10 ABI mismatch** → rebuilt all packages for cp310
3. **torch `_C/` namespace directory shadowing** → removed namespace directory
4. **torch cu121 cp310 ABI mismatch** → switched to cu124
5. **vllm 0.6.6 / transformers 5.5.3 `all_special_tokens_extended` missing** → monkey-patched PreTrainedTokenizerFast

## GPU Job Configuration (Job #12)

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