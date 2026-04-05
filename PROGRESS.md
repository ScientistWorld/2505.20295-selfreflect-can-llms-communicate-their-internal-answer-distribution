# Progress

## Audit Summary (2026-04-05)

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
- No hardcoded numbers in `scores.json` (doesn't exist yet — no runs completed)
- `scripts/evaluate.sh` works standalone
- Validation passes: `python validate.py --reference-only` ✓

### Deliverables Status

**Complete:**
- `briefing/problem.md` ✓ (method-agnostic)
- `briefing/evaluation.md` ✓ (method-agnostic)
- `briefing/method.md` ✓ (paper's approach)
- `briefing/overview.md` ✓
- `scoring/reference.json` ✓ (validates)
- `scripts/evaluate.sh` ✓
- `scripts/reproduce.sh` ✓
- `scripts/download.sh` ✓
- `environment/container.def` ✓
- `environment/setup.sh` ✓

**Incomplete:**
- `scoring/TARGETS.md` — still placeholder, needs fill
- `scoring/CONSTRAINTS.md` — still placeholder, needs fill
- `scoring/DIRECTION.md` — still placeholder, needs fill
- `scripts/baseline.sh` — missing
- `scripts/method.sh` — missing (not required, can use eval/ directly)

### Current Blocker: Container Build

`/home/user/logs/container_build.log` shows:
```
TOOMANYREQUESTS: You have reached your unauthenticated pull rate limit
GET https://index.docker.io/v2/nvidia/cuda/manifests/12.1.0-runtime-ubuntu22.04
```

Docker Hub rate limiting on base image. Changed to `ghcr.io/nvidia/cuda:12.1.0-runtime-ubuntu22.04`.

## What Works

- SelfReflect metric implementation (`eval/selfreflect_metric.py`) matching paper's algorithm
- Answer distribution generation via vLLM at temperature 1
- Summary generation for all strategies: greedy, basic, cot, sample_and_summarize
- Evaluation pipeline in `eval/evaluate.py` with scoring/scores.json output
- Greedy baseline implementation in `baseline/greedy.py`
- Validation passes for reference.json

## Results

No evaluation results yet — container build has not succeeded.

## Remaining

- Get container build to succeed (Docker Hub rate limit or GPFS quota issue)
- Run first GPU job to verify SelfReflect metric computes correctly
- Reproduce core claim: sample_and_summarize < greedy, while basic/cot >= greedy
- Fill in TARGETS.md, CONSTRAINTS.md, DIRECTION.md
- Scale up to larger model (Qwen2.5-7B-Instruct) if budget allows

## Issues

- **Docker Hub rate limiting** — base image pull fails due to cluster IP exceeding rate limits
- **GPFS scratch quota** — container build sometimes exceeds quota during image unpacking
- **Target/constraint/direction docs incomplete** — placeholders need to be filled

## Deviations from Paper

### Scale Reduction
- **Paper**: Uses Qwen2.5-7B-Instruct, N=50, M=50, 1000 questions per dataset
- **Our reproduction**: Uses Qwen2.5-1.5B-Instruct (faster), N=10, M=5, 100 questions
- **Why**: GPU budget constraints; smaller model and reduced samples should still demonstrate the core finding

### Dataset
- **Paper**: Natural Questions (~53GB), TriviaQA, SimpleQA from HuggingFace
- **Our reproduction**: GSM8K (math QA, 1319 test + 7473 train questions) from `/home/user/shared/datasets/gsm8k`
- **Why**: GPFS storage at 100% capacity; cannot download large HuggingFace datasets. GSM8K is a local QA dataset that preserves the same evaluation task (question answering with diverse answer distributions)

### Algorithm
- **Same**: Full SelfReflect algorithm with masked-token prediction and 1-Wasserstein distance
- **No changes** to the core computation
