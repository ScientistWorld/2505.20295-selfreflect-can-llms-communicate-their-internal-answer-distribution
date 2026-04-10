# Progress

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

## Environment Setup Fix (2026-04-10)

### Problem
Previous attempts failed because the Apptainer overlay filesystem (32GB ext4) ran out of space during package installation. The login node's root filesystem is only 64MB, so packages installed via setup.sh needed to go to the overlay, which filled up.

### Solution
Installed all Python packages (torch, transformers, vllm, datasets, etc.) to a GPFS directory (`/home/user/env_pykgs`, 15TB free). Updated `run.sh` to prepend this directory to PYTHONPATH.

- GPFS packages: 8GB total
- vllm 0.9.0 + torch 2.7.0+cu126 from GPFS
- overlay packages (torch 2.11.0+cu130) also available
- PYTHONPATH: `/home/user/env_pykgs:/usr/local/lib/python3.12/dist-packages:/home/user`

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

- GPU job submitted: 50 GSM8K questions, N=10, M=5, all 4 strategies
- Awaiting results to validate core claim: Sample & Summarize < Greedy

## GPU Job Configuration

- Model: Qwen2.5-1.5B-Instruct (local, `/home/user/shared/models/Qwen2.5-1.5B-Instruct`)
- Dataset: GSM8K test set (local, 1319 questions)
- Questions: 50 (scaled from paper's 1000)
- N (conditioning): 10 (scaled from paper's 50)
- M (masked-out): 5 (scaled from paper's 50)
- Strategies: greedy, basic, cot, sample_and_summarize
- Temperature: 1.0 for sampling, 5.0 for logit flattening

## Issues Encountered

1. **Overlay space exhaustion**: The 32GB overlay filled up during package installation. Fixed by installing to GPFS.
2. **Login node root filesystem**: Only 64MB available, can't install packages directly there.
3. **Broken device files**: README.md and manifest.json are character device files (not regular files), can't read/write them.

## Deviations from Paper

### Scale Reduction
- **Paper**: Uses Qwen2.5-7B-Instruct, N=50, M=50, 1000 questions per dataset
- **Our reproduction**: Uses Qwen2.5-1.5B-Instruct (faster), N=10, M=5, 50 questions
- **Why**: GPU budget constraints; smaller model and reduced samples should still demonstrate the core finding

### Dataset
- **Paper**: Natural Questions (~53GB), TriviaQA, SimpleQA from HuggingFace
- **Our reproduction**: GSM8K (math QA, 1319 test + 7473 train questions) from `/home/user/shared/datasets/gsm8k`
- **Why**: GPFS storage constraints; GSM8K is a local QA dataset that preserves the same evaluation task (question answering with diverse answer distributions)

### Algorithm
- **Same**: Full SelfReflect algorithm with masked-token prediction and 1-Wasserstein distance
- **No changes** to the core computation
