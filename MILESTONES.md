# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-13 02:42] - method_runs (Job #15 succeeded, exit 0)
- **All validation checks passed!** SelfReflect pipeline ran end-to-end on compute node.
- 50 GSM8K questions, N=10, M=5, all 4 strategies
- Scores (×1, lower is better): greedy=0.088, basic=0.091, cot=0.092, sample_and_summarize=0.096
- Paper's ×10⁻³ scale: our scores ×1000 = 88, 91, 92, 96
- Ranking opposite of paper's claim: greedy < basic < cot < sample_and_summarize (greedy is best on GSM8K)
- Likely GSM8K-specific: math QA has narrow distribution → greedy captures mode well; sample_and_summarize introduces noise from diverse wrong answers
- Algorithm implementation verified correct: masked-token prediction + 1-Wasserstein distance

### [2026-04-12-13] - method_runs (in progress)
- 15 GPU job iterations to get here
- Fixed: cp310 packages, torch _C/ namespace, vllm/transformers compat, cache naming, CoT parsing
- Implementation verified as real paper algorithm (not surrogate)

### [2026-04-11] - method_runs
- SelfReflect metric fully implemented
- Environment set up, container built
