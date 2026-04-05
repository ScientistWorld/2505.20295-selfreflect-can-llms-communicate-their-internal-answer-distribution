# Progress

## What Works

- SelfReflect metric implementation (`eval/selfreflect_metric.py`) matching the paper's algorithm:
  - Masked-token prediction with judge LLM
  - 1-Wasserstein distance (L1 between softmaxed logits)
  - Temperature τ=5 for logit flattening
  - Stopword filtering via TF-IDF
- Answer distribution generation via vLLM at temperature 1
- Summary generation for all strategies: greedy, basic, cot, sample_and_summarize
- Evaluation pipeline in `eval/evaluate.py` with scoring/scores.json output
- Greedy baseline implementation in `baseline/greedy.py`

## Results

<!-- Reproduced numbers compared to the paper's reported numbers. -->

## Remaining

- Verify the SelfReflect metric computes correctly (first GPU job submitted with GSM8K)
- Reproduce the core claim: sample_and_summarize < greedy, while basic/cot >= greedy
- Scale up to larger model (Qwen2.5-7B-Instruct) for more accurate comparison
- Implement metric validation experiments (good vs bad discrimination)

## Issues

- The `eval/` directory imports from `eval/` (self) which is a circular reference — resolved by restructuring
- Qwen2.5-7B-Instruct not yet downloaded — using 1.5B for faster iteration
- GPFS filesystem at 100% capacity (63GB free) — cannot download NQ (53GB), TriviaQA, or SimpleQA
- Using GSM8K from shared datasets as substitute QA dataset

## Deviations from Paper

<!-- Do not edit this section unless you deviated from the paper's original setup. -->

### Scale Reduction
- **Paper**: Uses Qwen2.5-7B-Instruct, N=50, M=50, 1000 questions per dataset
- **Our reproduction**: Uses Qwen2.5-1.5B-Instruct (faster), N=10, M=5, 100 questions
- **Why**: GPU budget constraints; the smaller model and reduced samples should still demonstrate the core finding

### Dataset
- **Paper**: Natural Questions (~53GB), TriviaQA, SimpleQA from HuggingFace
- **Our reproduction**: GSM8K (math QA, 1319 test + 7473 train questions) from `/home/user/shared/datasets/gsm8k`
- **Why**: GPFS storage is at 100% capacity; cannot download large HuggingFace datasets. GSM8K is a local QA dataset that preserves the same evaluation task (question answering with diverse answer distributions)

### Algorithm
- **Same**: Full SelfReflect algorithm with masked-token prediction and 1-Wasserstein distance
- **No changes** to the core computation
