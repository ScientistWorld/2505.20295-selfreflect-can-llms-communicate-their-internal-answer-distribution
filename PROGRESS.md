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

- Verify the SelfReflect metric computes correctly (first GPU job submitted)
- Reproduce the core claim: sample_and_summarize < greedy, while basic/cot >= greedy
- Scale up to larger model (Qwen2.5-7B-Instruct) for more accurate comparison
- Implement metric validation experiments (good vs bad discrimination)

## Issues

- The `eval/` directory imports from `eval/` (self) which is a circular reference — resolved by restructuring
- Qwen2.5-7B-Instruct not yet downloaded — using 1.5B for faster iteration

## Deviations from Paper

<!-- Do not edit this section unless you deviated from the paper's original setup. -->

### Scale Reduction
- **Paper**: Uses Qwen2.5-7B-Instruct, N=50, M=50, 1000 questions per dataset
- **Our reproduction**: Uses Qwen2.5-1.5B-Instruct (faster), N=10, M=5, 100 questions
- **Why**: GPU budget constraints; the smaller model and reduced samples should still demonstrate the core finding

### Dataset
- **Paper**: Natural Questions, TriviaQA, SimpleQA from HuggingFace
- **Our reproduction**: Natural Questions (default) — same source

### Algorithm
- **Same**: Full SelfReflect algorithm with masked-token prediction and 1-Wasserstein distance
- **No changes** to the core computation
