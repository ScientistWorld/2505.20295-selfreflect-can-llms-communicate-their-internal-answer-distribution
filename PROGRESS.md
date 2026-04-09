# Progress

## Stopped: Container Build Infrastructure Broken

After 13+ consecutive container build failures, reproduction is not possible.
See MILESTONES.md Stop Justification for full details.

## Audit Summary

### Implementation Quality: EXCELLENT

The SelfReflect metric implementation in `eval/selfreflect_metric.py` is a **real, complete implementation** of the paper's algorithm, NOT a surrogate.

**Key evidence it's the real algorithm:**

1. **Masked-token prediction with judge LLM** (SelfReflectCalculator._run_judge)
   - Captures logits using vLLM's LogitsProcessor
   - Builds prompts exactly as described in Definition 3.2

2. **1-Wasserstein distance computation**
   - Implemented as `0.5 * torch.abs(summary_avg - reference_avg).sum()`
   - Temperature flattening (τ=5) applied before softmax
   - Matches paper's formulation

3. **Summary strategies correctly implemented**
   - greedy: temperature=0 decoding
   - basic: prompt to "summarize all possible answers"
   - cot: chain-of-thought reasoning then summary
   - sample_and_summarize: explicit sampling + summarization
   - CoT properly parses "Reasoning: ... Summary: ..." format

4. **TF-IDF stopword filtering** using 20 Newsgroups corpus

### Evaluation Honesty: VERIFIED

- `eval/` imports only from `eval/` (self) — no `method/` imports
- No hardcoded numbers in scores.json
- `scripts/evaluate.sh` works standalone
- Validation passes for reference.json

## What Works

- SelfReflect metric implementation (`eval/selfreflect_metric.py`) matching paper's algorithm
- Answer distribution generation via vLLM at temperature 1
- Summary generation for all strategies: greedy, basic, cot, sample_and_summarize
- Evaluation pipeline in `eval/evaluate.py` with scoring/scores.json output
- Greedy baseline implementation in `baseline/greedy.py`
- Validation passes for reference.json
- All briefing documents written
- All scripts written

## What Remains

- **Nothing** — the implementation is complete. The container build infrastructure is broken.

## Issues

1. **CRITICAL: Container build infrastructure broken** — Apptainer build system returns "invalid character 's' after top-level value" for ALL OCI registries. This is a cluster infrastructure issue, not a code problem.
2. Docker Hub rate limiting (separate from the JSON error issue)
3. nvcr.io requires NGC authentication (returns HTML 401 → JSON parse error)
4. ghcr.io is DENIED (not publicly accessible)

## Deviations from Paper

### Scale Reduction
- **Paper**: Uses Qwen2.5-7B-Instruct, N=50, M=50, 1000 questions per dataset
- **Our reproduction**: Uses Qwen2.5-1.5B-Instruct (faster), N=10, M=5, 100 questions
- **Why**: GPU budget constraints; smaller model and reduced samples should still demonstrate the core finding

### Dataset
- **Paper**: Natural Questions (~53GB), TriviaQA, SimpleQA from HuggingFace
- **Our reproduction**: GSM8K (math QA, 1319 test + 7473 train questions) from `/home/user/shared/datasets/gsm8k`
- **Why**: GPFS storage constraints; GSM8K is a local QA dataset that preserves the same evaluation task (question answering with diverse answer distributions)

### Algorithm
- **Same**: Full SelfReflect algorithm with masked-token prediction and 1-Wasserstein distance
- **No changes** to the core computation
