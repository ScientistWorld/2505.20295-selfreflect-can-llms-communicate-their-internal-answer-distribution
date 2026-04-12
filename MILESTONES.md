# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-11] - method_runs (in progress)
- SelfReflect metric fully implemented in `eval/selfreflect_metric.py`
- Evaluation pipeline in `eval/evaluate.py` with proper scoring/scores.json output
- Environment set up: Qwen2.5-1.5B-Instruct model, GSM8K dataset, vLLM + PyTorch
- Container definition and setup scripts ready
- GPU job submitted: 50 GSM8K questions, N=10, M=5, all 4 strategies
- Core claim to validate: greedy ≥ basic/CoT, sample_and_summarize < greedy

## Stop Justification

_Job submission pending — GPU job queued for execution._
