# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-12] - method_runs (in progress)
- Resuming from previous agent's work
- Container built successfully (1.7GB SIF at /home/user/environment/container.sif)
- All deliverables in place: eval/, scripts/, scoring/, briefing/, environment/
- Implementation verified as real paper algorithm (masked-token prediction + 1-Wasserstein distance)
- Model (Qwen2.5-1.5B-Instruct) and dataset (GSM8K) available locally
- Submitting GPU job to validate end-to-end execution

### [2026-04-11] - method_runs
- SelfReflect metric fully implemented in `eval/selfreflect_metric.py`
- Evaluation pipeline in `eval/evaluate.py` with proper scoring/scores.json output
- Environment set up: Qwen2.5-1.5B-Instruct model, GSM8K dataset, vLLM + PyTorch
- Container definition and setup scripts ready
- GPU job submitted: 50 GSM8K questions, N=10, M=5, all 4 strategies
- Core claim to validate: greedy ≥ basic/CoT, sample_and_summarize < greedy

## Stop Justification
- Job submission pending — GPU job queued for execution.
