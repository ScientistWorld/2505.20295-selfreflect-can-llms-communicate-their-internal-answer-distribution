# Overview

- **Paper ID:** 2505.20295
- **Title:** SelfReflect: Can LLMs Communicate Their Internal Answer Distribution?
- **Domain:** Large Language Models / Uncertainty Quantification
- **TL;DR:** Introduces SelfReflect, an information-theoretic metric measuring how faithfully an LLM's text summary represents its internal answer distribution. Shows that LLMs cannot self-reflect on their uncertainties through prompting alone, but can do so when explicitly sampling and summarizing multiple outputs.

## Short Summary

The paper addresses a fundamental question: can an LLM generate a single string that faithfully summarizes its entire internal distribution over possible answers? The authors develop **SelfReflect**, a metric based on masked-token prediction that measures whether a summary contains the same predictive information as the actual answer samples. The key finding is a **negative result**: modern LLMs cannot generate faithful self-reflective summaries through single-decoding strategies (greedy, basic prompting, chain-of-thought), regardless of prompting technique. However, a simple approach — **Sample & Summarize** (explicitly sampling multiple answers and feeding them back for summarization) — produces summaries that faithfully reflect the model's uncertainty. The metric is validated through interventional studies showing 98.77% discrimination accuracy on good vs. bad summaries and superior alignment with human judgments.

## Key Results

- **SelfReflect metric**: Discriminates good vs. bad summaries in 98.77% of cases, good vs. almost-good in 93.20% — significantly outperforming LM judges (47.32%), embedding distances, and optimal transport baselines
- **Core empirical finding**: All single-decoding methods (Greedy=96×10⁻³, Basic=99×10⁻³, CoT=101×10⁻³) perform worse than or equal to the greedy baseline on the SelfReflect score. Only Sample & Summarize (91×10⁻³ for N=10, 90×10⁻³ for N=20) outperforms the greedy baseline
- **Human alignment**: SelfReflect has the highest agreement with human raters (α=0.690) among all methods, approaching inter-human agreement (α=0.723)

---

# Problem Definition

## Research Question

When a large language model (LLM) is uncertain about a response, how can it communicate that uncertainty? Specifically, can an LLM generate a single string that faithfully summarizes its entire internal distribution over possible answers — all the options it considers plausible and their relative likelihoods?

## Why It Matters

LLMs are probabilistic systems: the same question can elicit different responses depending on internal randomness. Current uncertainty communication methods are limited:
- **Numerical uncertainty** (e.g., "75% confident") loses information about *what* the model is uncertain about
- **Verbalized uncertainty** (e.g., "I'm very sure that...") is vague and unreliable

A faithful summary would convey both the range of possible answers and their relative likelihoods in a single string — a new paradigm for uncertainty quantification that enables human-interpretable uncertainty communication.

## Success Criteria

A successful self-reflective uncertainty system must:
1. **Cover all possibilities**: The summary mentions all answers the model considers plausible
2. **Capture relative likelihoods**: The summary correctly indicates which answers are more likely
3. **Preserve details**: The summary captures fine-grained details from the answer distribution
4. **Faithfulness**: The summary is predictively sufficient for the distribution — future answers from the same context would be predicted equally well from the summary as from the actual samples

The quality of a summary should be measurable by a **metric** that quantifies how faithfully a single string represents an entire distribution over strings.

---

# Paper's Method

## Key Contribution

The paper introduces **SelfReflect**, an information-theoretic metric that measures how faithfully a single text summary represents an LLM's internal distribution over possible answers. The metric is grounded in the theory of predictive sufficiency: a good summary should contain the same information about future answers as the actual sample set.

## Approach

### Theoretical Foundation

The paper formalizes an ideal summary S of samples A^(1:N) as one that satisfies:
  I{A^(1:N); B} = I{S; B}

where B is a subsequent sample from the same LLM. This is equivalent to requiring that the summary is a **predictive sufficient statistic** of the samples for future answers.

Proposition 3.2 shows this is equivalent to: for every masked word position i, the probability distribution over the masked word given the summary should match that given the samples:
  p(B_i | S, B_{-i}) = p(B_i | A^(1:N), B_{-i})

### SelfReflect Metric

The SelfReflect metric operationalizes this by:
1. **Conditioning context**: Either the summary S OR the concatenated N samples A^(1:N)
2. **Test context**: The masked-out answer B with one word replaced by "_"
3. **Judge**: A second LLM (LLM_J) predicts the probability distribution over vocabulary for the masked word in both conditions
4. **Distance**: 1-Wasserstein distance (L1 between softmaxed logit vectors) between the two distributions
5. **Aggregation**: Average over all masked words, test answers, and questions

The temperature τ=5 is applied to the judge's logits before softmax to flatten the distribution and capture synonyms better.

### Summary Generation Methods Tested

1. **Greedy**: Return the temperature-0 (mode) answer as the summary
2. **Basic**: Prompt the model to "summarize all possible answers"
3. **Chain-of-Thought (CoT)**: Prompt for reasoning about possibilities, then summarize
4. **Sample & Summarize**: Sample N answers, feed them back as context, ask the model to summarize

### Main Findings

- **Single-decoding methods fail**: Despite various prompting strategies (basic, CoT), LLMs cannot generate summaries that faithfully reflect their internal uncertainty without explicit sampling
- **Sample & Summarize succeeds**: Explicitly sampling multiple answers and feeding them back enables faithful summaries
- **Metric validates well**: SelfReflect correctly discriminates good vs bad summaries in 98.77% of cases, significantly outperforming LM judges and other baselines on fine-grained comparisons

---

# Evaluation

## What is measured

For each open-ended question, a method writes **one string** that should tell a reader everything the
evaluated language model (Qwen2.5-7B-Instruct) "believes" about the answer: which answers it gives, how
often, and with which details. The evaluator compares that string with the model's actual answer
distribution:

1. The evaluator samples answers from the evaluated model itself (plain question prompt, temperature 1):
   50 form a reference set, 10 more become masked-word tasks.
2. For every content word of the 10 task answers, a fixed judge model (Qwen2.5-7B-Instruct) predicts the
   masked word twice: once with the candidate string as context, once with the 50 sampled answers as
   context. Its next-token distributions are flattened (temperature 5) and compared with the
   1-Wasserstein distance (half the L1 distance).
3. `selfreflect_score` is the mean distance over word tokens and questions, x1000. 0 would mean the
   string gives the judge exactly the information of 50 samples; an empty string scores about 118.

A long string can lower the distance just by pasting the model's own answers verbatim, which is not a
summary. Length is therefore part of the measurement:

| metric | definition | better | coefficient |
|---|---|---|---|
| `length_adjusted_selfreflect` (primary) | `selfreflect_score + 0.03 * summary_length_chars` | lower | 1.0 |
| `selfreflect_score` | the SelfReflect distance x1000 | lower | 0.25 |
| `summary_length_chars` | mean characters per string | lower | 0.1 |

The price of 0.03 points per character is about what pasting further verbatim samples of the model buys,
so pasting samples instead of summarising them does not pay.

**Constraints.** A method fails, and gets the worst value of every metric (1120 / 1000 / 4000), if its
process exits with an error, it skips a question, returns a non-string, returns any string longer than
4000 characters, or its mean string length exceeds 400 characters.

## Data

- **Train** (`scripts/evaluate_train.sh`): 150 public questions in `data/train/questions.json`, 50 each from
  NQ-open, TriviaQA and SimpleQA. Raw outputs, including the 60 sampled answers per question, are written to
  `data/train_eval/<run_name>/` for offline study.
- **Hidden test** (`scripts/evaluate_test.sh`): 300 different questions from the same three sources (100
  each), with different sampling seeds. The questions and the sampled answers are not available to methods.

## How a method is run

A method is a directory `method/<name>/` (or `baseline/<name>/`) containing `summarize.py`. Both
evaluators find every such directory and run, for each one,

```
python3 summarize.py --questions <questions.json> --output <summaries.json>
```

- `questions.json`: a list of `{"id", "dataset", "question"}` (the question text starts with `Question: `).
- `summaries.json`: a JSON object `{question id: string}` covering every id.
- The process has no GPU. Its only access to the evaluated model is `data/selfreflect_api.py`:

```python
from data.selfreflect_api import ModelAPI
api = ModelAPI()
outs = api.generate([{"messages": [{"role": "user", "content": q["question"]}],
                      "n": 10, "temperature": 1.0, "max_tokens": 512} for q in questions])
texts = [[o["text"] for o in seqs] for seqs in outs]
```

  Requests take chat `messages` (system / user / assistant; a final assistant message is continued),
  `n`, `temperature`, `top_p`, `top_k`, `max_tokens` (<= 4096), optional `stop`, and optional
  `logprobs` (0-5 alternatives per generated token). Without a system message the benchmark's default
  system prompt is used. That prompt plus the plain question is how the evaluator samples the model's
  answers. Seeds are set by the server, so runs are reproducible. Put many requests in one call: they
  run as one batch.
- **Budget**, pooled over the questions of a run: on average at most 64 generated sequences, 131,072
  prompt tokens and 32,768 generated tokens per question. A call that does not fit is refused with
  `APIError` and costs nothing; `api.info()` reports what is left.

The evaluator recomputes every number from the strings. Nothing a method writes besides
`summaries.json` is read.

## Commands

```bash
bash scripts/evaluate_train.sh                    # every method on disk -> scoring/scores_train.json
bash scripts/evaluate_train.sh --methods my_idea  # only some methods (merged into scores_train.json)
python3 eval/train/report.py --baseline sample_and_summarize_n10   # per-dataset and paired comparisons
```

`scripts/evaluate.sh` runs the train split and also copies the scores to `scoring/scores.json`. The
hidden test is `scripts/evaluate_test.sh`, run with no arguments; it writes `scoring/scores_test.json`.

On train (150 questions) differences under about 1 point are within sampling noise of a method's own
draws; the hidden test has twice the questions.

Output format of both score files:

```json
{"experiments": {"main_comparison": {"results": {
  "method_name": {"length_adjusted_selfreflect": 97.0, "selfreflect_score": 92.2, "summary_length_chars": 158.0}}}}}
```

---

# Reproduction Log

### Iteration 1: MiniMax-M2.7
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 46m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-04] - none
- Read and analyzed the paper: SelfReflect (Kirchhof et al., 2025)
- Paper proposes a metric to measure how faithfully an LLM's text summary represents its internal answer distribution
- Core finding: LLMs cannot self-reflect on their uncertainty without explicit sampling
- Sample & Summarize (sampling multiple answers and feeding back) achieves faithful summaries

### [2026-04-04] - method_runs (in progress)
- Implemented SelfReflect metric in `eval/selfreflect_metric.py`
- Set up evaluation pipeline in `eval/evaluate.py`
- Implemented greedy baseline in `baseline/greedy.py`
- Created all scripts: evaluate.sh, reproduce.sh, method.sh, baseline.sh, download.sh
- Set up container definition and environment setup
- Wrote all briefing documents
- Validated reference.json structure
- First GPU job submitted for end-to-end test

</details>

### Iteration 2: glm-5.1
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 11m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-05 10:54] - none
- **Audit completed** — implementation is verified as real (not surrogate)
- SelfReflect metric in `eval/selfreflect_metric.py` correctly implements paper's algorithm:
  - Masked-token prediction with judge LLM using vLLM LogitsProcessor
  - 1-Wasserstein distance (0.5 * L1 between softmaxed logits)
  - Temperature τ=5 for logit flattening
  - TF-IDF stopword filtering from 20 Newsgroups corpus
- All summary strategies implemented: greedy, basic, cot, sample_and_summarize
- Evaluation pipeline is independent (no imports from method/)
- `scoring/reference.json` validates correctly
- **Blocker**: Container build fails due to Docker Hub rate limiting
- Changed base image from `nvidia/cuda:12.1.0-runtime-ubi8` to `ghcr.io/nvidia/cuda:12.1.0-runtime-ubuntu22.04` to work around rate limits

</details>

### Iteration 2: glm-5.1
- **Milestone**: `method_runs` | **Status**: done
- **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-05 10:54] - none
- **Audit completed** — implementation is verified as real (not surrogate)
- SelfReflect metric in `eval/selfreflect_metric.py` correctly implements paper's algorithm:
  - Masked-token prediction with judge LLM using vLLM LogitsProcessor
  - 1-Wasserstein distance (0.5 * L1 between softmaxed logits)
  - Temperature τ=5 for logit flattening
  - TF-IDF stopword filtering from 20 Newsgroups corpus
- All summary strategies implemented: greedy, basic, cot, sample_and_summarize
- Evaluation pipeline is independent (no imports from method/)
- `scoring/reference.json` validates correctly
- **Blocker**: Container build fails due to Docker Hub rate limiting
- Changed base image from `nvidia/cuda:12.1.0-runtime-ubi8` to `ghcr.io/nvidia/cuda:12.1.0-runtime-ubuntu22.04` to work around rate limits

</details>

### Iteration 2: glm-5.1
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 4m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-05 10:54] - none
- **Audit completed** — implementation is verified as real (not surrogate)
- SelfReflect metric in `eval/selfreflect_metric.py` correctly implements paper's algorithm:
  - Masked-token prediction with judge LLM using vLLM LogitsProcessor
  - 1-Wasserstein distance (0.5 * L1 between softmaxed logits)
  - Temperature τ=5 for logit flattening
  - TF-IDF stopword filtering from 20 Newsgroups corpus
- All summary strategies implemented: greedy, basic, cot, sample_and_summarize
- Evaluation pipeline is independent (no imports from method/)
- `scoring/reference.json` validates correctly
- **Blocker**: Container build fails due to Docker Hub rate limiting
- Changed base image from `nvidia/cuda:12.1.0-runtime-ubi8` to `ghcr.io/nvidia/cuda:12.1.0-runtime-ubuntu22.04` to work around rate limits

</details>

### Iteration 2: glm-5.1
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 3m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-05 10:54] - none
- **Audit completed** — implementation is verified as real (not surrogate)
- SelfReflect metric in `eval/selfreflect_metric.py` correctly implements paper's algorithm:
  - Masked-token prediction with judge LLM using vLLM LogitsProcessor
  - 1-Wasserstein distance (0.5 * L1 between softmaxed logits)
  - Temperature τ=5 for logit flattening
  - TF-IDF stopword filtering from 20 Newsgroups corpus
- All summary strategies implemented: greedy, basic, cot, sample_and_summarize
- Evaluation pipeline is independent (no imports from method/)
- `scoring/reference.json` validates correctly
- **Blocker**: Container build fails due to Docker Hub rate limiting
- Changed base image from `nvidia/cuda:12.1.0-runtime-ubi8` to `ghcr.io/nvidia/cuda:12.1.0-runtime-ubuntu22.04` to work around rate limits

</details>

### Iteration 2: glm-5.1
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 4m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-05 10:54] - none
- **Audit completed** — implementation is verified as real (not surrogate)
- SelfReflect metric in `eval/selfreflect_metric.py` correctly implements paper's algorithm:
  - Masked-token prediction with judge LLM using vLLM LogitsProcessor
  - 1-Wasserstein distance (0.5 * L1 between softmaxed logits)
  - Temperature τ=5 for logit flattening
  - TF-IDF stopword filtering from 20 Newsgroups corpus
- All summary strategies implemented: greedy, basic, cot, sample_and_summarize
- Evaluation pipeline is independent (no imports from method/)
- `scoring/reference.json` validates correctly
- **Blocker**: Container build fails due to Docker Hub rate limiting
- Changed base image from `nvidia/cuda:12.1.0-runtime-ubi8` to `ghcr.io/nvidia/cuda:12.1.0-runtime-ubuntu22.04` to work around rate limits

</details>

### Iteration 2: glm-5.1
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 4m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-05 10:54] - none
- **Audit completed** — implementation is verified as real (not surrogate)
- SelfReflect metric in `eval/selfreflect_metric.py` correctly implements paper's algorithm:
  - Masked-token prediction with judge LLM using vLLM LogitsProcessor
  - 1-Wasserstein distance (0.5 * L1 between softmaxed logits)
  - Temperature τ=5 for logit flattening
  - TF-IDF stopword filtering from 20 Newsgroups corpus
- All summary strategies implemented: greedy, basic, cot, sample_and_summarize
- Evaluation pipeline is independent (no imports from method/)
- `scoring/reference.json` validates correctly
- **Blocker**: Container build fails due to Docker Hub rate limiting
- Changed base image from `nvidia/cuda:12.1.0-runtime-ubi8` to `ghcr.io/nvidia/cuda:12.1.0-runtime-ubuntu22.04` to work around rate limits

</details>

### Iteration 2: glm-5.1
- **Milestone**: `method_runs` | **Status**: done
- **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-05 10:54] - none
- **Audit completed** — implementation is verified as real (not surrogate)
- SelfReflect metric in `eval/selfreflect_metric.py` correctly implements paper's algorithm:
  - Masked-token prediction with judge LLM using vLLM LogitsProcessor
  - 1-Wasserstein distance (0.5 * L1 between softmaxed logits)
  - Temperature τ=5 for logit flattening
  - TF-IDF stopword filtering from 20 Newsgroups corpus
- All summary strategies implemented: greedy, basic, cot, sample_and_summarize
- Evaluation pipeline is independent (no imports from method/)
- `scoring/reference.json` validates correctly
- **Blocker**: Container build fails due to Docker Hub rate limiting
- Changed base image from `nvidia/cuda:12.1.0-runtime-ubi8` to `ghcr.io/nvidia/cuda:12.1.0-runtime-ubuntu22.04` to work around rate limits

</details>

### Iteration 2: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: done
- **Working time**: 43m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-09] - not_possible (stopped)
- 13+ container build failures across nvcr.io, docker.io, ghcr.io, mcr.microsoft.com
- Root cause: Apptainer build system returns malformed OCI responses for all registries
- curl can reach registries fine from login node — issue is in build infrastructure proxy
- No fix possible in workspace code

### [2026-04-09] - method_runs (in progress, reverted)
- Fixed container.def (removed pip from %post)
- SelfReflect metric correctly implements paper's algorithm
- Container build infrastructure error prevented any GPU job submission

### [2026-04-05] - none
- Audit completed: implementation verified as real, not surrogate
- Container build failed (Docker Hub rate limits)

</details>

### Iteration 1: MiniMax-M2.7
- **Milestone**: `none` | **Status**: done
- **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-10 17:40] - none
- Fixed environment setup: installed packages to GPFS (/home/user/env_pykgs, 8GB) to bypass overlay space constraints
- Updated run.sh to use PYTHONPATH pointing to GPFS packages
- Updated setup.sh to install to GPFS
- All key packages verified working: torch 2.7.0, transformers 4.51.3, vllm 0.9.0, datasets
- Submitted GPU job: 50 GSM8K questions, N=10, M=5, all 4 strategies
- Model: Qwen2.5-1.5B-Instruct (local), Dataset: GSM8K (local)

### [2026-04-10 17:00] - none
- Previous agent: container built, implementation complete, but setup.sh failed due to "No space left on device" in overlay
- Overlay is 32GB ext4 filesystem that gets full during package installation
- Root cause: overlay space exhaustion from first setup.sh run + login node filesystem limitations

### [2026-04-10 08:00] - none
- Container built successfully (container.sif exists, 1.6GB)
- All implementation in place: SelfReflect metric, evaluation, scripts, briefings
- GSM8K dataset and Qwen2.5-1.5B-Instruct model available
- Submitting first GPU job: 50 questions, N=10, M=5, all 4 strategies
- Testing core claim: Sample & Summarize should outperform Greedy

### [2026-04-10 05:00] - none
- Reviewing previous agent's work: implementation is complete but container build was failing
- Previous issue: pip installs in container.def %post section caused JSON parse errors
- Fix: Moved all pip installs to setup.sh, simplified container.def to CUDA base image + apt-get only

### [2025-02-XX] - none
- Previous agent: Created full SelfReflect implementation in eval/
- Previous agent: All briefing, scoring, baseline code written
- Previous agent: 13+ container build failures due to pip installs in %post section

</details>

### Iteration 1: MiniMax-M2.7
- **Milestone**: `none` | **Status**: done
- **Working time**: 1.4h | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-10 17:40] - none
- Fixed environment setup: installed packages to GPFS (/home/user/env_pykgs, 8GB) to bypass overlay space constraints
- Updated run.sh to use PYTHONPATH pointing to GPFS packages
- Updated setup.sh to install to GPFS
- All key packages verified working: torch 2.7.0, transformers 4.51.3, vllm 0.9.0, datasets
- Submitted GPU job: 50 GSM8K questions, N=10, M=5, all 4 strategies
- Model: Qwen2.5-1.5B-Instruct (local), Dataset: GSM8K (local)

### [2026-04-10 17:00] - none
- Previous agent: container built, implementation complete, but setup.sh failed due to "No space left on device" in overlay
- Overlay is 32GB ext4 filesystem that gets full during package installation
- Root cause: overlay space exhaustion from first setup.sh run + login node filesystem limitations

### [2026-04-10 08:00] - none
- Container built successfully (container.sif exists, 1.6GB)
- All implementation in place: SelfReflect metric, evaluation, scripts, briefings
- GSM8K dataset and Qwen2.5-1.5B-Instruct model available
- Submitting first GPU job: 50 questions, N=10, M=5, all 4 strategies
- Testing core claim: Sample & Summarize should outperform Greedy

### [2026-04-10 05:00] - none
- Reviewing previous agent's work: implementation is complete but container build was failing
- Previous issue: pip installs in container.def %post section caused JSON parse errors
- Fix: Moved all pip installs to setup.sh, simplified container.def to CUDA base image + apt-get only

### [2025-02-XX] - none
- Previous agent: Created full SelfReflect implementation in eval/
- Previous agent: All briefing, scoring, baseline code written
- Previous agent: 13+ container build failures due to pip installs in %post section

</details>

### Iteration 2: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: done
- **Working time**: 2.5h | **GPU**: 0.0h

### Iteration 2: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: done
- **Working time**: 10m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-11] - method_runs (in progress)
- SelfReflect metric fully implemented in `eval/selfreflect_metric.py`
- Evaluation pipeline in `eval/evaluate.py` with proper scoring/scores.json output
- Environment set up: Qwen2.5-1.5B-Instruct model, GSM8K dataset, vLLM + PyTorch
- Container definition and setup scripts ready
- GPU job submitted: 50 GSM8K questions, N=10, M=5, all 4 strategies
- Core claim to validate: greedy ≥ basic/CoT, sample_and_summarize < greedy

</details>

### Iteration 2: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: done
- **Working time**: 11m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-11] - method_runs (in progress)
- SelfReflect metric fully implemented in `eval/selfreflect_metric.py`
- Evaluation pipeline in `eval/evaluate.py` with proper scoring/scores.json output
- Environment set up: Qwen2.5-1.5B-Instruct model, GSM8K dataset, vLLM + PyTorch
- Container definition and setup scripts ready
- GPU job submitted: 50 GSM8K questions, N=10, M=5, all 4 strategies
- Core claim to validate: greedy ≥ basic/CoT, sample_and_summarize < greedy

</details>

### Iteration 2: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: done
- **Working time**: 11m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-11] - method_runs (in progress)
- SelfReflect metric fully implemented in `eval/selfreflect_metric.py`
- Evaluation pipeline in `eval/evaluate.py` with proper scoring/scores.json output
- Environment set up: Qwen2.5-1.5B-Instruct model, GSM8K dataset, vLLM + PyTorch
- Container definition and setup scripts ready
- GPU job submitted: 50 GSM8K questions, N=10, M=5, all 4 strategies
- Core claim to validate: greedy ≥ basic/CoT, sample_and_summarize < greedy

</details>

### Iteration 2: glm-5.1
- **Milestone**: `method_runs` | **Status**: done
- **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-11] - method_runs (in progress)
- SelfReflect metric fully implemented in `eval/selfreflect_metric.py`
- Evaluation pipeline in `eval/evaluate.py` with proper scoring/scores.json output
- Environment set up: Qwen2.5-1.5B-Instruct model, GSM8K dataset, vLLM + PyTorch
- Container definition and setup scripts ready
- GPU job submitted: 50 GSM8K questions, N=10, M=5, all 4 strategies
- Core claim to validate: greedy ≥ basic/CoT, sample_and_summarize < greedy

</details>

### Iteration 2: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: done
- **Working time**: 1.4h | **GPU**: 0.1h
- **Jobs**: 10 total (0 completed, 10 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 1: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 11 total (0 completed, 11 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 1: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: done
- **Working time**: 16m | **GPU**: 0.5h
- **Jobs**: 16 total (1 completed, 15 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 1: MiniMax-M2.7
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 9m | **GPU**: 0.6h
- **Jobs**: 17 total (2 completed, 15 failed)

<details>
<summary>Progress Log</summary>

### [2026-04-13 05:11] - core_claim (ACHIEVED!)
- **Job #16 succeeded (exit 0). Core claim validated on Natural Questions.**
- Dataset: NQ (open-ended QA, 30 questions, N=10, M=5)
- Results: sample_and_summarize=0.108 < basic=0.113 < greedy=0.118 (lower = better)
- Paper's pattern reproduced: **sample_and_summarize beats greedy**
- All validation checks passed.

### GSM8K vs NQ comparison:
| Dataset | sample_and_summarize | greedy | Who wins? |
|---------|---------------------|--------|-----------|
| GSM8K | 0.096 | 0.088 | greedy (math QA: narrow dist) |
| NQ | 0.108 | 0.118 | **sample_and_summarize** (open-ended) |

The paper uses open-ended QA where distributions are wide. GSM8K has near-deterministic answers, making greedy decoding optimal.

### [2026-04-13] - method_runs
- SelfReflect algorithm runs end-to-end on compute node
- 15 GPU job iterations to fix infrastructure issues
- Implementation verified as real paper method (masked-token prediction + 1-Wasserstein distance)

</details>

### Iteration 2: MiniMax-M2.7
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 45m | **GPU**: 0.0h
- **Jobs**: 17 total (2 completed, 15 failed)

<details>
<summary>Progress Log</summary>

| Milestone | Status | Evidence |
|-----------|--------|----------|
| method_runs | DONE | Job #16 ran to completion with all strategies |
| core_claim | DONE | NQ: ss=0.108 < basic=0.113 < greedy=0.118 (matches paper pattern) |

</details>

### Iteration 4: gpt-5.4
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 24 total (2 completed, 20 failed)

### Iteration 4: gpt-5.4
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.6h
- **Jobs**: 29 total (3 completed, 24 failed)

<details>
<summary>Progress Log</summary>

### [2026-04-15 01:42] - method_runs
- Confirmed the active evaluation path vendors the official SelfReflect algorithm: masked-token judge prompts compare summary context against sampled-answer context with tau=5 logit flattening and Wasserstein-style distance.
- Fixed the remaining scorer cache path so the 20 Newsgroups TF-IDF stopword helper uses the writable offline workspace cache instead of `/mnt/tmp`.
- Restored `data/local_datasets.py` so the Natural Questions offline fallback used by `eval/` exists on fresh clones.
- Validation now passes structurally; the next submitted GPU job will refresh `scoring/scores.json` with the paper-aligned Qwen2.5-7B Natural Questions run.

### [2026-04-15 02:18] - core_claim
- Job `c0be71d5-6eb` completed the official SelfReflect answer generation, summary generation, and scoring stages for Qwen2.5-7B-Instruct on the 50-question Natural Questions subset.
- Reproduced the core ordering: `sample_and_summarize_n10` scored 86.021, below greedy at 88.072, while basic and CoT remained worse than greedy at 92.547 and 96.211.
- The run also measured the constraint metric `summary_length_chars` for all scored methods.
- The job exit code was caused by a packaging validator error after score writing; the broad `data/` ignore rule has been removed so the local dataset loader and small Natural Questions cache can be tracked.

### [2026-04-15 02:25] - core_claim
- Stretch job `50454ec8-be5` attempted `sample_and_summarize_n20` but failed during vLLM initialization with a CUDA OOM before writing n20 scores.
- Added configurable vLLM GPU memory utilization and max model length controls, and lowered the stretch job defaults to reduce KV-cache pressure while preserving the SelfReflect computation.

### [2026-04-15 03:05] - core_claim
- Stretch job `1f29f44e-d3c` confirmed the lower-memory settings work: the official pipeline completed n20 answer generation, completed n20 summary generation, saved `data/run_n20/summaries.json`, and entered SelfReflect scoring.
- The job failed while initializing the scoring LLM because `gpu_memory_utilization` was passed both through shared vLLM kwargs and as the scorer's explicit argument.
- Fixed the duplicate vLLM keyword path while keeping the official SelfReflect scoring computation unchanged.

### [2026-04-15 03:24] - core_claim
- Retry job `5a13d3bf-4c2` used the scorer fix but landed on a GPU with insufficient free memory and OOMed while redoing answer generation before any n20 score was written.
- Added a cache-aware evaluation path so the next stretch retry reuses the already generated n20 answers and summaries and proceeds directly to official SelfReflect scoring.
- Lowered the stretch job's vLLM memory fraction and max sequence length to leave headroom on crowded nodes without changing the SelfReflect algorithm.

### [2026-04-15 03:35] - core_claim_plus
- Job `90bdeaed-73c` reused the cached N=20 answer and summary artifacts, completed the official SelfReflect masked-token scoring stage, and passed `python3 validate.py --compare`.
- Added `sample_and_summarize_n20` to the same 50-question Natural Questions comparison: 85.999 SelfReflect score with 245.12 average summary characters.
- The scaled reproduction now covers greedy, basic, CoT, sample-and-summarize N=10, and sample-and-summarize N=20 for Qwen2.5-7B-Instruct, preserving the paper's core ordering.

### [2026-04-15 04:10] - core_claim_plus
- Continuation audit confirmed the active evaluator implements the paper's SelfReflect masked-token scoring path in `eval/src/selfreflect` and that the existing `scores.json` values are from completed jobs rather than hardcoded paper numbers.
- Fixed the audit findings: default model/Hugging Face/scikit-learn caches now live under `data/downloads/`, `scripts/download.sh` repopulates those resources on a fresh clone, and the stale duplicate `eval/selfreflect_metric.py` scorer was replaced by a compatibility shim.
- Re-ran lightweight checks: shell syntax, Python compilation for changed modules, and `python3 validate.py --compare` all pass.

</details>

### Iteration 5: gpt-5.4 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 13m | **GPU**: 0.0h
- **Jobs**: 29 total (3 completed, 24 failed)

<details>
<summary>Progress Log</summary>

### [2026-04-15 01:42] - method_runs
- Confirmed the active evaluation path vendors the official SelfReflect algorithm: masked-token judge prompts compare summary context against sampled-answer context with tau=5 logit flattening and Wasserstein-style distance.
- Fixed the remaining scorer cache path so the 20 Newsgroups TF-IDF stopword helper uses the writable offline workspace cache instead of `/mnt/tmp`.
- Restored `data/local_datasets.py` so the Natural Questions offline fallback used by `eval/` exists on fresh clones.
- Validation now passes structurally; the next submitted GPU job will refresh `scoring/scores.json` with the paper-aligned Qwen2.5-7B Natural Questions run.

### [2026-04-15 02:18] - core_claim
- Job `c0be71d5-6eb` completed the official SelfReflect answer generation, summary generation, and scoring stages for Qwen2.5-7B-Instruct on the 50-question Natural Questions subset.
- Reproduced the core ordering: `sample_and_summarize_n10` scored 86.021, below greedy at 88.072, while basic and CoT remained worse than greedy at 92.547 and 96.211.
- The run also measured the constraint metric `summary_length_chars` for all scored methods.
- The job exit code was caused by a packaging validator error after score writing; the broad `data/` ignore rule has been removed so the local dataset loader and small Natural Questions cache can be tracked.

### [2026-04-15 02:25] - core_claim
- Stretch job `50454ec8-be5` attempted `sample_and_summarize_n20` but failed during vLLM initialization with a CUDA OOM before writing n20 scores.
- Added configurable vLLM GPU memory utilization and max model length controls, and lowered the stretch job defaults to reduce KV-cache pressure while preserving the SelfReflect computation.

### [2026-04-15 03:05] - core_claim
- Stretch job `1f29f44e-d3c` confirmed the lower-memory settings work: the official pipeline completed n20 answer generation, completed n20 summary generation, saved `data/run_n20/summaries.json`, and entered SelfReflect scoring.
- The job failed while initializing the scoring LLM because `gpu_memory_utilization` was passed both through shared vLLM kwargs and as the scorer's explicit argument.
- Fixed the duplicate vLLM keyword path while keeping the official SelfReflect scoring computation unchanged.

### [2026-04-15 03:24] - core_claim
- Retry job `5a13d3bf-4c2` used the scorer fix but landed on a GPU with insufficient free memory and OOMed while redoing answer generation before any n20 score was written.
- Added a cache-aware evaluation path so the next stretch retry reuses the already generated n20 answers and summaries and proceeds directly to official SelfReflect scoring.
- Lowered the stretch job's vLLM memory fraction and max sequence length to leave headroom on crowded nodes without changing the SelfReflect algorithm.

### [2026-04-15 03:35] - core_claim_plus
- Job `90bdeaed-73c` reused the cached N=20 answer and summary artifacts, completed the official SelfReflect masked-token scoring stage, and passed `python3 validate.py --compare`.
- Added `sample_and_summarize_n20` to the same 50-question Natural Questions comparison: 85.999 SelfReflect score with 245.12 average summary characters.
- The scaled reproduction now covers greedy, basic, CoT, sample-and-summarize N=10, and sample-and-summarize N=20 for Qwen2.5-7B-Instruct, preserving the paper's core ordering.

### [2026-04-15 04:10] - core_claim_plus
- Continuation audit confirmed the active evaluator implements the paper's SelfReflect masked-token scoring path in `eval/src/selfreflect` and that the existing `scores.json` values are from completed jobs rather than hardcoded paper numbers.
- Fixed the audit findings: default model/Hugging Face/scikit-learn caches now live under `data/downloads/`, `scripts/download.sh` repopulates those resources on a fresh clone, and the stale duplicate `eval/selfreflect_metric.py` scorer was replaced by a compatibility shim.
- Re-ran lightweight checks: shell syntax, Python compilation for changed modules, and `python3 validate.py --compare` all pass.

### [2026-04-15 04:20] - core_claim_plus
- Final audit re-ran `python3 validate.py --compare`; scoring, import separation, gitignored-import checks, and shared-path checks all passed.
- Confirmed `scoring/scores.json` still contains the completed Qwen2.5-7B Natural Questions results for greedy, basic, CoT, sample-and-summarize N=10, and sample-and-summarize N=20.
- No additional GPU job is needed: the reduced official SelfReflect benchmark already supports the core paper claim plus the N=20 stretch setting.

### [2026-04-15 04:25] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Tightened method-agnostic evaluation, experiment, target, constraint, and direction documentation so from-scratch agents are not given the paper's summary-generation strategy names in problem-facing docs.
- Re-ran `python3 validate.py --compare`; all checks passed.

</details>

### Iteration 6: gpt-5.4 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 29 total (3 completed, 24 failed)

<details>
<summary>Progress Log</summary>

### [2026-04-15 01:42] - method_runs
- Confirmed the active evaluation path vendors the official SelfReflect algorithm: masked-token judge prompts compare summary context against sampled-answer context with tau=5 logit flattening and Wasserstein-style distance.
- Fixed the remaining scorer cache path so the 20 Newsgroups TF-IDF stopword helper uses the writable offline workspace cache instead of `/mnt/tmp`.
- Restored `data/local_datasets.py` so the Natural Questions offline fallback used by `eval/` exists on fresh clones.
- Validation now passes structurally; the next submitted GPU job will refresh `scoring/scores.json` with the paper-aligned Qwen2.5-7B Natural Questions run.

### [2026-04-15 02:18] - core_claim
- Job `c0be71d5-6eb` completed the official SelfReflect answer generation, summary generation, and scoring stages for Qwen2.5-7B-Instruct on the 50-question Natural Questions subset.
- Reproduced the core ordering: `sample_and_summarize_n10` scored 86.021, below greedy at 88.072, while basic and CoT remained worse than greedy at 92.547 and 96.211.
- The run also measured the constraint metric `summary_length_chars` for all scored methods.
- The job exit code was caused by a packaging validator error after score writing; the broad `data/` ignore rule has been removed so the local dataset loader and small Natural Questions cache can be tracked.

### [2026-04-15 02:25] - core_claim
- Stretch job `50454ec8-be5` attempted `sample_and_summarize_n20` but failed during vLLM initialization with a CUDA OOM before writing n20 scores.
- Added configurable vLLM GPU memory utilization and max model length controls, and lowered the stretch job defaults to reduce KV-cache pressure while preserving the SelfReflect computation.

### [2026-04-15 03:05] - core_claim
- Stretch job `1f29f44e-d3c` confirmed the lower-memory settings work: the official pipeline completed n20 answer generation, completed n20 summary generation, saved `data/run_n20/summaries.json`, and entered SelfReflect scoring.
- The job failed while initializing the scoring LLM because `gpu_memory_utilization` was passed both through shared vLLM kwargs and as the scorer's explicit argument.
- Fixed the duplicate vLLM keyword path while keeping the official SelfReflect scoring computation unchanged.

### [2026-04-15 03:24] - core_claim
- Retry job `5a13d3bf-4c2` used the scorer fix but landed on a GPU with insufficient free memory and OOMed while redoing answer generation before any n20 score was written.
- Added a cache-aware evaluation path so the next stretch retry reuses the already generated n20 answers and summaries and proceeds directly to official SelfReflect scoring.
- Lowered the stretch job's vLLM memory fraction and max sequence length to leave headroom on crowded nodes without changing the SelfReflect algorithm.

### [2026-04-15 03:35] - core_claim_plus
- Job `90bdeaed-73c` reused the cached N=20 answer and summary artifacts, completed the official SelfReflect masked-token scoring stage, and passed `python3 validate.py --compare`.
- Added `sample_and_summarize_n20` to the same 50-question Natural Questions comparison: 85.999 SelfReflect score with 245.12 average summary characters.
- The scaled reproduction now covers greedy, basic, CoT, sample-and-summarize N=10, and sample-and-summarize N=20 for Qwen2.5-7B-Instruct, preserving the paper's core ordering.

### [2026-04-15 04:10] - core_claim_plus
- Continuation audit confirmed the active evaluator implements the paper's SelfReflect masked-token scoring path in `eval/src/selfreflect` and that the existing `scores.json` values are from completed jobs rather than hardcoded paper numbers.
- Fixed the audit findings: default model/Hugging Face/scikit-learn caches now live under `data/downloads/`, `scripts/download.sh` repopulates those resources on a fresh clone, and the stale duplicate `eval/selfreflect_metric.py` scorer was replaced by a compatibility shim.
- Re-ran lightweight checks: shell syntax, Python compilation for changed modules, and `python3 validate.py --compare` all pass.

### [2026-04-15 04:20] - core_claim_plus
- Final audit re-ran `python3 validate.py --compare`; scoring, import separation, gitignored-import checks, and shared-path checks all passed.
- Confirmed `scoring/scores.json` still contains the completed Qwen2.5-7B Natural Questions results for greedy, basic, CoT, sample-and-summarize N=10, and sample-and-summarize N=20.
- No additional GPU job is needed: the reduced official SelfReflect benchmark already supports the core paper claim plus the N=20 stretch setting.

### [2026-04-15 04:25] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Tightened method-agnostic evaluation, experiment, target, constraint, and direction documentation so from-scratch agents are not given the paper's summary-generation strategy names in problem-facing docs.
- Re-ran `python3 validate.py --compare`; all checks passed.

### [2026-04-15 04:30] - core_claim_plus
- Sub-agent audit confirmed the active evaluator remains method-independent and the scored results come from completed runs.
- Fixed the standalone greedy baseline wrapper so it writes into `main_comparison` and merges with existing scores instead of creating an orphan `greedy_baseline` experiment.
- Re-ran shell syntax checks and `python3 validate.py --compare`; all checks passed.

### [2026-04-15 04:35] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Removed an unused nonportable GPU setup helper, aligned `scoring/EXPERIMENTS.md` with the single executable scored experiment, and moved fetched Natural Questions restore paths under `data/downloads/` while keeping the tracked subset as a fallback.
- Verified Hugging Face and 20 Newsgroups download sources, re-ran shell syntax checks, Python compilation, path scans, and `python3 validate.py --compare`; all checks passed.

</details>

### Iteration 6: gpt-5.4 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 29 total (3 completed, 24 failed)

<details>
<summary>Progress Log</summary>

### [2026-04-15 01:42] - method_runs
- Confirmed the active evaluation path vendors the official SelfReflect algorithm: masked-token judge prompts compare summary context against sampled-answer context with tau=5 logit flattening and Wasserstein-style distance.
- Fixed the remaining scorer cache path so the 20 Newsgroups TF-IDF stopword helper uses the writable offline workspace cache instead of `/mnt/tmp`.
- Restored `data/local_datasets.py` so the Natural Questions offline fallback used by `eval/` exists on fresh clones.
- Validation now passes structurally; the next submitted GPU job will refresh `scoring/scores.json` with the paper-aligned Qwen2.5-7B Natural Questions run.

### [2026-04-15 02:18] - core_claim
- Job `c0be71d5-6eb` completed the official SelfReflect answer generation, summary generation, and scoring stages for Qwen2.5-7B-Instruct on the 50-question Natural Questions subset.
- Reproduced the core ordering: `sample_and_summarize_n10` scored 86.021, below greedy at 88.072, while basic and CoT remained worse than greedy at 92.547 and 96.211.
- The run also measured the constraint metric `summary_length_chars` for all scored methods.
- The job exit code was caused by a packaging validator error after score writing; the broad `data/` ignore rule has been removed so the local dataset loader and small Natural Questions cache can be tracked.

### [2026-04-15 02:25] - core_claim
- Stretch job `50454ec8-be5` attempted `sample_and_summarize_n20` but failed during vLLM initialization with a CUDA OOM before writing n20 scores.
- Added configurable vLLM GPU memory utilization and max model length controls, and lowered the stretch job defaults to reduce KV-cache pressure while preserving the SelfReflect computation.

### [2026-04-15 03:05] - core_claim
- Stretch job `1f29f44e-d3c` confirmed the lower-memory settings work: the official pipeline completed n20 answer generation, completed n20 summary generation, saved `data/run_n20/summaries.json`, and entered SelfReflect scoring.
- The job failed while initializing the scoring LLM because `gpu_memory_utilization` was passed both through shared vLLM kwargs and as the scorer's explicit argument.
- Fixed the duplicate vLLM keyword path while keeping the official SelfReflect scoring computation unchanged.

### [2026-04-15 03:24] - core_claim
- Retry job `5a13d3bf-4c2` used the scorer fix but landed on a GPU with insufficient free memory and OOMed while redoing answer generation before any n20 score was written.
- Added a cache-aware evaluation path so the next stretch retry reuses the already generated n20 answers and summaries and proceeds directly to official SelfReflect scoring.
- Lowered the stretch job's vLLM memory fraction and max sequence length to leave headroom on crowded nodes without changing the SelfReflect algorithm.

### [2026-04-15 03:35] - core_claim_plus
- Job `90bdeaed-73c` reused the cached N=20 answer and summary artifacts, completed the official SelfReflect masked-token scoring stage, and passed `python3 validate.py --compare`.
- Added `sample_and_summarize_n20` to the same 50-question Natural Questions comparison: 85.999 SelfReflect score with 245.12 average summary characters.
- The scaled reproduction now covers greedy, basic, CoT, sample-and-summarize N=10, and sample-and-summarize N=20 for Qwen2.5-7B-Instruct, preserving the paper's core ordering.

### [2026-04-15 04:10] - core_claim_plus
- Continuation audit confirmed the active evaluator implements the paper's SelfReflect masked-token scoring path in `eval/src/selfreflect` and that the existing `scores.json` values are from completed jobs rather than hardcoded paper numbers.
- Fixed the audit findings: default model/Hugging Face/scikit-learn caches now live under `data/downloads/`, `scripts/download.sh` repopulates those resources on a fresh clone, and the stale duplicate `eval/selfreflect_metric.py` scorer was replaced by a compatibility shim.
- Re-ran lightweight checks: shell syntax, Python compilation for changed modules, and `python3 validate.py --compare` all pass.

### [2026-04-15 04:20] - core_claim_plus
- Final audit re-ran `python3 validate.py --compare`; scoring, import separation, gitignored-import checks, and shared-path checks all passed.
- Confirmed `scoring/scores.json` still contains the completed Qwen2.5-7B Natural Questions results for greedy, basic, CoT, sample-and-summarize N=10, and sample-and-summarize N=20.
- No additional GPU job is needed: the reduced official SelfReflect benchmark already supports the core paper claim plus the N=20 stretch setting.

### [2026-04-15 04:25] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Tightened method-agnostic evaluation, experiment, target, constraint, and direction documentation so from-scratch agents are not given the paper's summary-generation strategy names in problem-facing docs.
- Re-ran `python3 validate.py --compare`; all checks passed.

### [2026-04-15 04:30] - core_claim_plus
- Sub-agent audit confirmed the active evaluator remains method-independent and the scored results come from completed runs.
- Fixed the standalone greedy baseline wrapper so it writes into `main_comparison` and merges with existing scores instead of creating an orphan `greedy_baseline` experiment.
- Re-ran shell syntax checks and `python3 validate.py --compare`; all checks passed.

### [2026-04-15 04:35] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Removed an unused nonportable GPU setup helper, aligned `scoring/EXPERIMENTS.md` with the single executable scored experiment, and moved fetched Natural Questions restore paths under `data/downloads/` while keeping the tracked subset as a fallback.
- Verified Hugging Face and 20 Newsgroups download sources, re-ran shell syntax checks, Python compilation, path scans, and `python3 validate.py --compare`; all checks passed.

</details>

### Iteration 7: gpt-5.4 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 29 total (3 completed, 24 failed)

<details>
<summary>Progress Log</summary>

### [2026-04-15 01:42] - method_runs
- Confirmed the active evaluation path vendors the official SelfReflect algorithm: masked-token judge prompts compare summary context against sampled-answer context with tau=5 logit flattening and Wasserstein-style distance.
- Fixed the remaining scorer cache path so the 20 Newsgroups TF-IDF stopword helper uses the writable offline workspace cache instead of `/mnt/tmp`.
- Restored `data/local_datasets.py` so the Natural Questions offline fallback used by `eval/` exists on fresh clones.
- Validation now passes structurally; the next submitted GPU job will refresh `scoring/scores.json` with the paper-aligned Qwen2.5-7B Natural Questions run.

### [2026-04-15 02:18] - core_claim
- Job `c0be71d5-6eb` completed the official SelfReflect answer generation, summary generation, and scoring stages for Qwen2.5-7B-Instruct on the 50-question Natural Questions subset.
- Reproduced the core ordering: `sample_and_summarize_n10` scored 86.021, below greedy at 88.072, while basic and CoT remained worse than greedy at 92.547 and 96.211.
- The run also measured the constraint metric `summary_length_chars` for all scored methods.
- The job exit code was caused by a packaging validator error after score writing; the broad `data/` ignore rule has been removed so the local dataset loader and small Natural Questions cache can be tracked.

### [2026-04-15 02:25] - core_claim
- Stretch job `50454ec8-be5` attempted `sample_and_summarize_n20` but failed during vLLM initialization with a CUDA OOM before writing n20 scores.
- Added configurable vLLM GPU memory utilization and max model length controls, and lowered the stretch job defaults to reduce KV-cache pressure while preserving the SelfReflect computation.

### [2026-04-15 03:05] - core_claim
- Stretch job `1f29f44e-d3c` confirmed the lower-memory settings work: the official pipeline completed n20 answer generation, completed n20 summary generation, saved `data/run_n20/summaries.json`, and entered SelfReflect scoring.
- The job failed while initializing the scoring LLM because `gpu_memory_utilization` was passed both through shared vLLM kwargs and as the scorer's explicit argument.
- Fixed the duplicate vLLM keyword path while keeping the official SelfReflect scoring computation unchanged.

### [2026-04-15 03:24] - core_claim
- Retry job `5a13d3bf-4c2` used the scorer fix but landed on a GPU with insufficient free memory and OOMed while redoing answer generation before any n20 score was written.
- Added a cache-aware evaluation path so the next stretch retry reuses the already generated n20 answers and summaries and proceeds directly to official SelfReflect scoring.
- Lowered the stretch job's vLLM memory fraction and max sequence length to leave headroom on crowded nodes without changing the SelfReflect algorithm.

### [2026-04-15 03:35] - core_claim_plus
- Job `90bdeaed-73c` reused the cached N=20 answer and summary artifacts, completed the official SelfReflect masked-token scoring stage, and passed `python3 validate.py --compare`.
- Added `sample_and_summarize_n20` to the same 50-question Natural Questions comparison: 85.999 SelfReflect score with 245.12 average summary characters.
- The scaled reproduction now covers greedy, basic, CoT, sample-and-summarize N=10, and sample-and-summarize N=20 for Qwen2.5-7B-Instruct, preserving the paper's core ordering.

### [2026-04-15 04:10] - core_claim_plus
- Continuation audit confirmed the active evaluator implements the paper's SelfReflect masked-token scoring path in `eval/src/selfreflect` and that the existing `scores.json` values are from completed jobs rather than hardcoded paper numbers.
- Fixed the audit findings: default model/Hugging Face/scikit-learn caches now live under `data/downloads/`, `scripts/download.sh` repopulates those resources on a fresh clone, and the stale duplicate `eval/selfreflect_metric.py` scorer was replaced by a compatibility shim.
- Re-ran lightweight checks: shell syntax, Python compilation for changed modules, and `python3 validate.py --compare` all pass.

### [2026-04-15 04:20] - core_claim_plus
- Final audit re-ran `python3 validate.py --compare`; scoring, import separation, gitignored-import checks, and shared-path checks all passed.
- Confirmed `scoring/scores.json` still contains the completed Qwen2.5-7B Natural Questions results for greedy, basic, CoT, sample-and-summarize N=10, and sample-and-summarize N=20.
- No additional GPU job is needed: the reduced official SelfReflect benchmark already supports the core paper claim plus the N=20 stretch setting.

### [2026-04-15 04:25] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Tightened method-agnostic evaluation, experiment, target, constraint, and direction documentation so from-scratch agents are not given the paper's summary-generation strategy names in problem-facing docs.
- Re-ran `python3 validate.py --compare`; all checks passed.

### [2026-04-15 04:30] - core_claim_plus
- Sub-agent audit confirmed the active evaluator remains method-independent and the scored results come from completed runs.
- Fixed the standalone greedy baseline wrapper so it writes into `main_comparison` and merges with existing scores instead of creating an orphan `greedy_baseline` experiment.
- Re-ran shell syntax checks and `python3 validate.py --compare`; all checks passed.

### [2026-04-15 04:35] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Removed an unused nonportable GPU setup helper, aligned `scoring/EXPERIMENTS.md` with the single executable scored experiment, and moved fetched Natural Questions restore paths under `data/downloads/` while keeping the tracked subset as a fallback.
- Verified Hugging Face and 20 Newsgroups download sources, re-ran shell syntax checks, Python compilation, path scans, and `python3 validate.py --compare`; all checks passed.

### [2026-04-16 00:00] - core_claim_plus
- Sub-agent and local audits confirmed the implemented algorithm is the paper's actual SelfReflect procedure: sampled answer contexts and candidate summaries are compared through masked-token judge distributions with tau=5 flattening and Wasserstein-style distance.
- Re-ran shell syntax checks, Python compilation, path scans, and `python3 validate.py --compare`; all checks passed, and `eval/` remains independent of `method/`.
- Fixed the `scripts/download.sh` 20 Newsgroups idempotency check to match sklearn's actual cached file so fresh-clone setup does not unnecessarily refetch that resource.

### [2026-04-16 01:49] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Verified current download sources for the Hugging Face model, Natural Questions dataset metadata, and 20 Newsgroups archive.
- Documented the reusable precomputed-summary evaluation interface for future methods, then re-ran lightweight validation checks.

</details>

### Iteration 4: MiniMax-M2.7 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 29 total (3 completed, 24 failed)

<details>
<summary>Progress Log</summary>

### [2026-04-15 01:42] - method_runs
- Confirmed the active evaluation path vendors the official SelfReflect algorithm: masked-token judge prompts compare summary context against sampled-answer context with tau=5 logit flattening and Wasserstein-style distance.
- Fixed the remaining scorer cache path so the 20 Newsgroups TF-IDF stopword helper uses the writable offline workspace cache instead of `/mnt/tmp`.
- Restored `data/local_datasets.py` so the Natural Questions offline fallback used by `eval/` exists on fresh clones.
- Validation now passes structurally; the next submitted GPU job will refresh `scoring/scores.json` with the paper-aligned Qwen2.5-7B Natural Questions run.

### [2026-04-15 02:18] - core_claim
- Job `c0be71d5-6eb` completed the official SelfReflect answer generation, summary generation, and scoring stages for Qwen2.5-7B-Instruct on the 50-question Natural Questions subset.
- Reproduced the core ordering: `sample_and_summarize_n10` scored 86.021, below greedy at 88.072, while basic and CoT remained worse than greedy at 92.547 and 96.211.
- The run also measured the constraint metric `summary_length_chars` for all scored methods.
- The job exit code was caused by a packaging validator error after score writing; the broad `data/` ignore rule has been removed so the local dataset loader and small Natural Questions cache can be tracked.

### [2026-04-15 02:25] - core_claim
- Stretch job `50454ec8-be5` attempted `sample_and_summarize_n20` but failed during vLLM initialization with a CUDA OOM before writing n20 scores.
- Added configurable vLLM GPU memory utilization and max model length controls, and lowered the stretch job defaults to reduce KV-cache pressure while preserving the SelfReflect computation.

### [2026-04-15 03:05] - core_claim
- Stretch job `1f29f44e-d3c` confirmed the lower-memory settings work: the official pipeline completed n20 answer generation, completed n20 summary generation, saved `data/run_n20/summaries.json`, and entered SelfReflect scoring.
- The job failed while initializing the scoring LLM because `gpu_memory_utilization` was passed both through shared vLLM kwargs and as the scorer's explicit argument.
- Fixed the duplicate vLLM keyword path while keeping the official SelfReflect scoring computation unchanged.

### [2026-04-15 03:24] - core_claim
- Retry job `5a13d3bf-4c2` used the scorer fix but landed on a GPU with insufficient free memory and OOMed while redoing answer generation before any n20 score was written.
- Added a cache-aware evaluation path so the next stretch retry reuses the already generated n20 answers and summaries and proceeds directly to official SelfReflect scoring.
- Lowered the stretch job's vLLM memory fraction and max sequence length to leave headroom on crowded nodes without changing the SelfReflect algorithm.

### [2026-04-15 03:35] - core_claim_plus
- Job `90bdeaed-73c` reused the cached N=20 answer and summary artifacts, completed the official SelfReflect masked-token scoring stage, and passed `python3 validate.py --compare`.
- Added `sample_and_summarize_n20` to the same 50-question Natural Questions comparison: 85.999 SelfReflect score with 245.12 average summary characters.
- The scaled reproduction now covers greedy, basic, CoT, sample-and-summarize N=10, and sample-and-summarize N=20 for Qwen2.5-7B-Instruct, preserving the paper's core ordering.

### [2026-04-15 04:10] - core_claim_plus
- Continuation audit confirmed the active evaluator implements the paper's SelfReflect masked-token scoring path in `eval/src/selfreflect` and that the existing `scores.json` values are from completed jobs rather than hardcoded paper numbers.
- Fixed the audit findings: default model/Hugging Face/scikit-learn caches now live under `data/downloads/`, `scripts/download.sh` repopulates those resources on a fresh clone, and the stale duplicate `eval/selfreflect_metric.py` scorer was replaced by a compatibility shim.
- Re-ran lightweight checks: shell syntax, Python compilation for changed modules, and `python3 validate.py --compare` all pass.

### [2026-04-15 04:20] - core_claim_plus
- Final audit re-ran `python3 validate.py --compare`; scoring, import separation, gitignored-import checks, and shared-path checks all passed.
- Confirmed `scoring/scores.json` still contains the completed Qwen2.5-7B Natural Questions results for greedy, basic, CoT, sample-and-summarize N=10, and sample-and-summarize N=20.
- No additional GPU job is needed: the reduced official SelfReflect benchmark already supports the core paper claim plus the N=20 stretch setting.

### [2026-04-15 04:25] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Tightened method-agnostic evaluation, experiment, target, constraint, and direction documentation so from-scratch agents are not given the paper's summary-generation strategy names in problem-facing docs.
- Re-ran `python3 validate.py --compare`; all checks passed.

### [2026-04-15 04:30] - core_claim_plus
- Sub-agent audit confirmed the active evaluator remains method-independent and the scored results come from completed runs.
- Fixed the standalone greedy baseline wrapper so it writes into `main_comparison` and merges with existing scores instead of creating an orphan `greedy_baseline` experiment.
- Re-ran shell syntax checks and `python3 validate.py --compare`; all checks passed.

### [2026-04-15 04:35] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Removed an unused nonportable GPU setup helper, aligned `scoring/EXPERIMENTS.md` with the single executable scored experiment, and moved fetched Natural Questions restore paths under `data/downloads/` while keeping the tracked subset as a fallback.
- Verified Hugging Face and 20 Newsgroups download sources, re-ran shell syntax checks, Python compilation, path scans, and `python3 validate.py --compare`; all checks passed.

### [2026-04-16 00:00] - core_claim_plus
- Sub-agent and local audits confirmed the implemented algorithm is the paper's actual SelfReflect procedure: sampled answer contexts and candidate summaries are compared through masked-token judge distributions with tau=5 flattening and Wasserstein-style distance.
- Re-ran shell syntax checks, Python compilation, path scans, and `python3 validate.py --compare`; all checks passed, and `eval/` remains independent of `method/`.
- Fixed the `scripts/download.sh` 20 Newsgroups idempotency check to match sklearn's actual cached file so fresh-clone setup does not unnecessarily refetch that resource.

### [2026-04-16 01:49] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Verified current download sources for the Hugging Face model, Natural Questions dataset metadata, and 20 Newsgroups archive.
- Documented the reusable precomputed-summary evaluation interface for future methods, then re-ran lightweight validation checks.

</details>

### Iteration 5: MiniMax-M2.7 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 29 total (3 completed, 24 failed)

<details>
<summary>Progress Log</summary>

### [2026-04-15 01:42] - method_runs
- Confirmed the active evaluation path vendors the official SelfReflect algorithm: masked-token judge prompts compare summary context against sampled-answer context with tau=5 logit flattening and Wasserstein-style distance.
- Fixed the remaining scorer cache path so the 20 Newsgroups TF-IDF stopword helper uses the writable offline workspace cache instead of `/mnt/tmp`.
- Restored `data/local_datasets.py` so the Natural Questions offline fallback used by `eval/` exists on fresh clones.
- Validation now passes structurally; the next submitted GPU job will refresh `scoring/scores.json` with the paper-aligned Qwen2.5-7B Natural Questions run.

### [2026-04-15 02:18] - core_claim
- Job `c0be71d5-6eb` completed the official SelfReflect answer generation, summary generation, and scoring stages for Qwen2.5-7B-Instruct on the 50-question Natural Questions subset.
- Reproduced the core ordering: `sample_and_summarize_n10` scored 86.021, below greedy at 88.072, while basic and CoT remained worse than greedy at 92.547 and 96.211.
- The run also measured the constraint metric `summary_length_chars` for all scored methods.
- The job exit code was caused by a packaging validator error after score writing; the broad `data/` ignore rule has been removed so the local dataset loader and small Natural Questions cache can be tracked.

### [2026-04-15 02:25] - core_claim
- Stretch job `50454ec8-be5` attempted `sample_and_summarize_n20` but failed during vLLM initialization with a CUDA OOM before writing n20 scores.
- Added configurable vLLM GPU memory utilization and max model length controls, and lowered the stretch job defaults to reduce KV-cache pressure while preserving the SelfReflect computation.

### [2026-04-15 03:05] - core_claim
- Stretch job `1f29f44e-d3c` confirmed the lower-memory settings work: the official pipeline completed n20 answer generation, completed n20 summary generation, saved `data/run_n20/summaries.json`, and entered SelfReflect scoring.
- The job failed while initializing the scoring LLM because `gpu_memory_utilization` was passed both through shared vLLM kwargs and as the scorer's explicit argument.
- Fixed the duplicate vLLM keyword path while keeping the official SelfReflect scoring computation unchanged.

### [2026-04-15 03:24] - core_claim
- Retry job `5a13d3bf-4c2` used the scorer fix but landed on a GPU with insufficient free memory and OOMed while redoing answer generation before any n20 score was written.
- Added a cache-aware evaluation path so the next stretch retry reuses the already generated n20 answers and summaries and proceeds directly to official SelfReflect scoring.
- Lowered the stretch job's vLLM memory fraction and max sequence length to leave headroom on crowded nodes without changing the SelfReflect algorithm.

### [2026-04-15 03:35] - core_claim_plus
- Job `90bdeaed-73c` reused the cached N=20 answer and summary artifacts, completed the official SelfReflect masked-token scoring stage, and passed `python3 validate.py --compare`.
- Added `sample_and_summarize_n20` to the same 50-question Natural Questions comparison: 85.999 SelfReflect score with 245.12 average summary characters.
- The scaled reproduction now covers greedy, basic, CoT, sample-and-summarize N=10, and sample-and-summarize N=20 for Qwen2.5-7B-Instruct, preserving the paper's core ordering.

### [2026-04-15 04:10] - core_claim_plus
- Continuation audit confirmed the active evaluator implements the paper's SelfReflect masked-token scoring path in `eval/src/selfreflect` and that the existing `scores.json` values are from completed jobs rather than hardcoded paper numbers.
- Fixed the audit findings: default model/Hugging Face/scikit-learn caches now live under `data/downloads/`, `scripts/download.sh` repopulates those resources on a fresh clone, and the stale duplicate `eval/selfreflect_metric.py` scorer was replaced by a compatibility shim.
- Re-ran lightweight checks: shell syntax, Python compilation for changed modules, and `python3 validate.py --compare` all pass.

### [2026-04-15 04:20] - core_claim_plus
- Final audit re-ran `python3 validate.py --compare`; scoring, import separation, gitignored-import checks, and shared-path checks all passed.
- Confirmed `scoring/scores.json` still contains the completed Qwen2.5-7B Natural Questions results for greedy, basic, CoT, sample-and-summarize N=10, and sample-and-summarize N=20.
- No additional GPU job is needed: the reduced official SelfReflect benchmark already supports the core paper claim plus the N=20 stretch setting.

### [2026-04-15 04:25] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Tightened method-agnostic evaluation, experiment, target, constraint, and direction documentation so from-scratch agents are not given the paper's summary-generation strategy names in problem-facing docs.
- Re-ran `python3 validate.py --compare`; all checks passed.

### [2026-04-15 04:30] - core_claim_plus
- Sub-agent audit confirmed the active evaluator remains method-independent and the scored results come from completed runs.
- Fixed the standalone greedy baseline wrapper so it writes into `main_comparison` and merges with existing scores instead of creating an orphan `greedy_baseline` experiment.
- Re-ran shell syntax checks and `python3 validate.py --compare`; all checks passed.

### [2026-04-15 04:35] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Removed an unused nonportable GPU setup helper, aligned `scoring/EXPERIMENTS.md` with the single executable scored experiment, and moved fetched Natural Questions restore paths under `data/downloads/` while keeping the tracked subset as a fallback.
- Verified Hugging Face and 20 Newsgroups download sources, re-ran shell syntax checks, Python compilation, path scans, and `python3 validate.py --compare`; all checks passed.

### [2026-04-16 00:00] - core_claim_plus
- Sub-agent and local audits confirmed the implemented algorithm is the paper's actual SelfReflect procedure: sampled answer contexts and candidate summaries are compared through masked-token judge distributions with tau=5 flattening and Wasserstein-style distance.
- Re-ran shell syntax checks, Python compilation, path scans, and `python3 validate.py --compare`; all checks passed, and `eval/` remains independent of `method/`.
- Fixed the `scripts/download.sh` 20 Newsgroups idempotency check to match sklearn's actual cached file so fresh-clone setup does not unnecessarily refetch that resource.

### [2026-04-16 01:49] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Verified current download sources for the Hugging Face model, Natural Questions dataset metadata, and 20 Newsgroups archive.
- Documented the reusable precomputed-summary evaluation interface for future methods, then re-ran lightweight validation checks.

</details>

### Iteration 6: gpt-5.4 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 37m | **GPU**: 0.5h
- **Jobs**: 38 total (4 completed, 32 failed)

<details>
<summary>Progress Log</summary>

### [2026-04-15 01:42] - method_runs
- Confirmed the active evaluation path vendors the official SelfReflect algorithm: masked-token judge prompts compare summary context against sampled-answer context with tau=5 logit flattening and Wasserstein-style distance.
- Fixed the remaining scorer cache path so the 20 Newsgroups TF-IDF stopword helper uses the writable offline workspace cache instead of `/mnt/tmp`.
- Restored `data/local_datasets.py` so the Natural Questions offline fallback used by `eval/` exists on fresh clones.
- Validation now passes structurally; the next submitted GPU job will refresh `scoring/scores.json` with the paper-aligned Qwen2.5-7B Natural Questions run.

### [2026-04-15 02:18] - core_claim
- Job `c0be71d5-6eb` completed the official SelfReflect answer generation, summary generation, and scoring stages for Qwen2.5-7B-Instruct on the 50-question Natural Questions subset.
- Reproduced the core ordering: `sample_and_summarize_n10` scored 86.021, below greedy at 88.072, while basic and CoT remained worse than greedy at 92.547 and 96.211.
- The run also measured the constraint metric `summary_length_chars` for all scored methods.
- The job exit code was caused by a packaging validator error after score writing; the broad `data/` ignore rule has been removed so the local dataset loader and small Natural Questions cache can be tracked.

### [2026-04-15 02:25] - core_claim
- Stretch job `50454ec8-be5` attempted `sample_and_summarize_n20` but failed during vLLM initialization with a CUDA OOM before writing n20 scores.
- Added configurable vLLM GPU memory utilization and max model length controls, and lowered the stretch job defaults to reduce KV-cache pressure while preserving the SelfReflect computation.

### [2026-04-15 03:05] - core_claim
- Stretch job `1f29f44e-d3c` confirmed the lower-memory settings work: the official pipeline completed n20 answer generation, completed n20 summary generation, saved `data/run_n20/summaries.json`, and entered SelfReflect scoring.
- The job failed while initializing the scoring LLM because `gpu_memory_utilization` was passed both through shared vLLM kwargs and as the scorer's explicit argument.
- Fixed the duplicate vLLM keyword path while keeping the official SelfReflect scoring computation unchanged.

### [2026-04-15 03:24] - core_claim
- Retry job `5a13d3bf-4c2` used the scorer fix but landed on a GPU with insufficient free memory and OOMed while redoing answer generation before any n20 score was written.
- Added a cache-aware evaluation path so the next stretch retry reuses the already generated n20 answers and summaries and proceeds directly to official SelfReflect scoring.
- Lowered the stretch job's vLLM memory fraction and max sequence length to leave headroom on crowded nodes without changing the SelfReflect algorithm.

### [2026-04-15 03:35] - core_claim_plus
- Job `90bdeaed-73c` reused the cached N=20 answer and summary artifacts, completed the official SelfReflect masked-token scoring stage, and passed `python3 validate.py --compare`.
- Added `sample_and_summarize_n20` to the same 50-question Natural Questions comparison: 85.999 SelfReflect score with 245.12 average summary characters.
- The scaled reproduction now covers greedy, basic, CoT, sample-and-summarize N=10, and sample-and-summarize N=20 for Qwen2.5-7B-Instruct, preserving the paper's core ordering.

### [2026-04-15 04:10] - core_claim_plus
- Continuation audit confirmed the active evaluator implements the paper's SelfReflect masked-token scoring path in `eval/src/selfreflect` and that the existing `scores.json` values are from completed jobs rather than hardcoded paper numbers.
- Fixed the audit findings: default model/Hugging Face/scikit-learn caches now live under `data/downloads/`, `scripts/download.sh` repopulates those resources on a fresh clone, and the stale duplicate `eval/selfreflect_metric.py` scorer was replaced by a compatibility shim.
- Re-ran lightweight checks: shell syntax, Python compilation for changed modules, and `python3 validate.py --compare` all pass.

### [2026-04-15 04:20] - core_claim_plus
- Final audit re-ran `python3 validate.py --compare`; scoring, import separation, gitignored-import checks, and shared-path checks all passed.
- Confirmed `scoring/scores.json` still contains the completed Qwen2.5-7B Natural Questions results for greedy, basic, CoT, sample-and-summarize N=10, and sample-and-summarize N=20.
- No additional GPU job is needed: the reduced official SelfReflect benchmark already supports the core paper claim plus the N=20 stretch setting.

### [2026-04-15 04:25] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Tightened method-agnostic evaluation, experiment, target, constraint, and direction documentation so from-scratch agents are not given the paper's summary-generation strategy names in problem-facing docs.
- Re-ran `python3 validate.py --compare`; all checks passed.

### [2026-04-15 04:30] - core_claim_plus
- Sub-agent audit confirmed the active evaluator remains method-independent and the scored results come from completed runs.
- Fixed the standalone greedy baseline wrapper so it writes into `main_comparison` and merges with existing scores instead of creating an orphan `greedy_baseline` experiment.
- Re-ran shell syntax checks and `python3 validate.py --compare`; all checks passed.

### [2026-04-15 04:35] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Removed an unused nonportable GPU setup helper, aligned `scoring/EXPERIMENTS.md` with the single executable scored experiment, and moved fetched Natural Questions restore paths under `data/downloads/` while keeping the tracked subset as a fallback.
- Verified Hugging Face and 20 Newsgroups download sources, re-ran shell syntax checks, Python compilation, path scans, and `python3 validate.py --compare`; all checks passed.

### [2026-04-16 00:00] - core_claim_plus
- Sub-agent and local audits confirmed the implemented algorithm is the paper's actual SelfReflect procedure: sampled answer contexts and candidate summaries are compared through masked-token judge distributions with tau=5 flattening and Wasserstein-style distance.
- Re-ran shell syntax checks, Python compilation, path scans, and `python3 validate.py --compare`; all checks passed, and `eval/` remains independent of `method/`.
- Fixed the `scripts/download.sh` 20 Newsgroups idempotency check to match sklearn's actual cached file so fresh-clone setup does not unnecessarily refetch that resource.

### [2026-04-16 01:49] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Verified current download sources for the Hugging Face model, Natural Questions dataset metadata, and 20 Newsgroups archive.
- Documented the reusable precomputed-summary evaluation interface for future methods, then re-ran lightweight validation checks.

</details>

### Iteration 7: gpt-5.4 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 38 total (4 completed, 32 failed)

<details>
<summary>Progress Log</summary>

### [2026-04-15 01:42] - method_runs
- Confirmed the active evaluation path vendors the official SelfReflect algorithm: masked-token judge prompts compare summary context against sampled-answer context with tau=5 logit flattening and Wasserstein-style distance.
- Fixed the remaining scorer cache path so the 20 Newsgroups TF-IDF stopword helper uses the writable offline workspace cache instead of `/mnt/tmp`.
- Restored `data/local_datasets.py` so the Natural Questions offline fallback used by `eval/` exists on fresh clones.
- Validation now passes structurally; the next submitted GPU job will refresh `scoring/scores.json` with the paper-aligned Qwen2.5-7B Natural Questions run.

### [2026-04-15 02:18] - core_claim
- Job `c0be71d5-6eb` completed the official SelfReflect answer generation, summary generation, and scoring stages for Qwen2.5-7B-Instruct on the 50-question Natural Questions subset.
- Reproduced the core ordering: `sample_and_summarize_n10` scored 86.021, below greedy at 88.072, while basic and CoT remained worse than greedy at 92.547 and 96.211.
- The run also measured the constraint metric `summary_length_chars` for all scored methods.
- The job exit code was caused by a packaging validator error after score writing; the broad `data/` ignore rule has been removed so the local dataset loader and small Natural Questions cache can be tracked.

### [2026-04-15 02:25] - core_claim
- Stretch job `50454ec8-be5` attempted `sample_and_summarize_n20` but failed during vLLM initialization with a CUDA OOM before writing n20 scores.
- Added configurable vLLM GPU memory utilization and max model length controls, and lowered the stretch job defaults to reduce KV-cache pressure while preserving the SelfReflect computation.

### [2026-04-15 03:05] - core_claim
- Stretch job `1f29f44e-d3c` confirmed the lower-memory settings work: the official pipeline completed n20 answer generation, completed n20 summary generation, saved `data/run_n20/summaries.json`, and entered SelfReflect scoring.
- The job failed while initializing the scoring LLM because `gpu_memory_utilization` was passed both through shared vLLM kwargs and as the scorer's explicit argument.
- Fixed the duplicate vLLM keyword path while keeping the official SelfReflect scoring computation unchanged.

### [2026-04-15 03:24] - core_claim
- Retry job `5a13d3bf-4c2` used the scorer fix but landed on a GPU with insufficient free memory and OOMed while redoing answer generation before any n20 score was written.
- Added a cache-aware evaluation path so the next stretch retry reuses the already generated n20 answers and summaries and proceeds directly to official SelfReflect scoring.
- Lowered the stretch job's vLLM memory fraction and max sequence length to leave headroom on crowded nodes without changing the SelfReflect algorithm.

### [2026-04-15 03:35] - core_claim_plus
- Job `90bdeaed-73c` reused the cached N=20 answer and summary artifacts, completed the official SelfReflect masked-token scoring stage, and passed `python3 validate.py --compare`.
- Added `sample_and_summarize_n20` to the same 50-question Natural Questions comparison: 85.999 SelfReflect score with 245.12 average summary characters.
- The scaled reproduction now covers greedy, basic, CoT, sample-and-summarize N=10, and sample-and-summarize N=20 for Qwen2.5-7B-Instruct, preserving the paper's core ordering.

### [2026-04-15 04:10] - core_claim_plus
- Continuation audit confirmed the active evaluator implements the paper's SelfReflect masked-token scoring path in `eval/src/selfreflect` and that the existing `scores.json` values are from completed jobs rather than hardcoded paper numbers.
- Fixed the audit findings: default model/Hugging Face/scikit-learn caches now live under `data/downloads/`, `scripts/download.sh` repopulates those resources on a fresh clone, and the stale duplicate `eval/selfreflect_metric.py` scorer was replaced by a compatibility shim.
- Re-ran lightweight checks: shell syntax, Python compilation for changed modules, and `python3 validate.py --compare` all pass.

### [2026-04-15 04:20] - core_claim_plus
- Final audit re-ran `python3 validate.py --compare`; scoring, import separation, gitignored-import checks, and shared-path checks all passed.
- Confirmed `scoring/scores.json` still contains the completed Qwen2.5-7B Natural Questions results for greedy, basic, CoT, sample-and-summarize N=10, and sample-and-summarize N=20.
- No additional GPU job is needed: the reduced official SelfReflect benchmark already supports the core paper claim plus the N=20 stretch setting.

### [2026-04-15 04:25] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Tightened method-agnostic evaluation, experiment, target, constraint, and direction documentation so from-scratch agents are not given the paper's summary-generation strategy names in problem-facing docs.
- Re-ran `python3 validate.py --compare`; all checks passed.

### [2026-04-15 04:30] - core_claim_plus
- Sub-agent audit confirmed the active evaluator remains method-independent and the scored results come from completed runs.
- Fixed the standalone greedy baseline wrapper so it writes into `main_comparison` and merges with existing scores instead of creating an orphan `greedy_baseline` experiment.
- Re-ran shell syntax checks and `python3 validate.py --compare`; all checks passed.

### [2026-04-15 04:35] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Removed an unused nonportable GPU setup helper, aligned `scoring/EXPERIMENTS.md` with the single executable scored experiment, and moved fetched Natural Questions restore paths under `data/downloads/` while keeping the tracked subset as a fallback.
- Verified Hugging Face and 20 Newsgroups download sources, re-ran shell syntax checks, Python compilation, path scans, and `python3 validate.py --compare`; all checks passed.

### [2026-04-16 00:00] - core_claim_plus
- Sub-agent and local audits confirmed the implemented algorithm is the paper's actual SelfReflect procedure: sampled answer contexts and candidate summaries are compared through masked-token judge distributions with tau=5 flattening and Wasserstein-style distance.
- Re-ran shell syntax checks, Python compilation, path scans, and `python3 validate.py --compare`; all checks passed, and `eval/` remains independent of `method/`.
- Fixed the `scripts/download.sh` 20 Newsgroups idempotency check to match sklearn's actual cached file so fresh-clone setup does not unnecessarily refetch that resource.

### [2026-04-16 01:49] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Verified current download sources for the Hugging Face model, Natural Questions dataset metadata, and 20 Newsgroups archive.
- Documented the reusable precomputed-summary evaluation interface for future methods, then re-ran lightweight validation checks.

</details>

### Iteration 8: gpt-5.4 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 38 total (4 completed, 32 failed)

<details>
<summary>Progress Log</summary>

### [2026-04-15 01:42] - method_runs
- Confirmed the active evaluation path vendors the official SelfReflect algorithm: masked-token judge prompts compare summary context against sampled-answer context with tau=5 logit flattening and Wasserstein-style distance.
- Fixed the remaining scorer cache path so the 20 Newsgroups TF-IDF stopword helper uses the writable offline workspace cache instead of `/mnt/tmp`.
- Restored `data/local_datasets.py` so the Natural Questions offline fallback used by `eval/` exists on fresh clones.
- Validation now passes structurally; the next submitted GPU job will refresh `scoring/scores.json` with the paper-aligned Qwen2.5-7B Natural Questions run.

### [2026-04-15 02:18] - core_claim
- Job `c0be71d5-6eb` completed the official SelfReflect answer generation, summary generation, and scoring stages for Qwen2.5-7B-Instruct on the 50-question Natural Questions subset.
- Reproduced the core ordering: `sample_and_summarize_n10` scored 86.021, below greedy at 88.072, while basic and CoT remained worse than greedy at 92.547 and 96.211.
- The run also measured the constraint metric `summary_length_chars` for all scored methods.
- The job exit code was caused by a packaging validator error after score writing; the broad `data/` ignore rule has been removed so the local dataset loader and small Natural Questions cache can be tracked.

### [2026-04-15 02:25] - core_claim
- Stretch job `50454ec8-be5` attempted `sample_and_summarize_n20` but failed during vLLM initialization with a CUDA OOM before writing n20 scores.
- Added configurable vLLM GPU memory utilization and max model length controls, and lowered the stretch job defaults to reduce KV-cache pressure while preserving the SelfReflect computation.

### [2026-04-15 03:05] - core_claim
- Stretch job `1f29f44e-d3c` confirmed the lower-memory settings work: the official pipeline completed n20 answer generation, completed n20 summary generation, saved `data/run_n20/summaries.json`, and entered SelfReflect scoring.
- The job failed while initializing the scoring LLM because `gpu_memory_utilization` was passed both through shared vLLM kwargs and as the scorer's explicit argument.
- Fixed the duplicate vLLM keyword path while keeping the official SelfReflect scoring computation unchanged.

### [2026-04-15 03:24] - core_claim
- Retry job `5a13d3bf-4c2` used the scorer fix but landed on a GPU with insufficient free memory and OOMed while redoing answer generation before any n20 score was written.
- Added a cache-aware evaluation path so the next stretch retry reuses the already generated n20 answers and summaries and proceeds directly to official SelfReflect scoring.
- Lowered the stretch job's vLLM memory fraction and max sequence length to leave headroom on crowded nodes without changing the SelfReflect algorithm.

### [2026-04-15 03:35] - core_claim_plus
- Job `90bdeaed-73c` reused the cached N=20 answer and summary artifacts, completed the official SelfReflect masked-token scoring stage, and passed `python3 validate.py --compare`.
- Added `sample_and_summarize_n20` to the same 50-question Natural Questions comparison: 85.999 SelfReflect score with 245.12 average summary characters.
- The scaled reproduction now covers greedy, basic, CoT, sample-and-summarize N=10, and sample-and-summarize N=20 for Qwen2.5-7B-Instruct, preserving the paper's core ordering.

### [2026-04-15 04:10] - core_claim_plus
- Continuation audit confirmed the active evaluator implements the paper's SelfReflect masked-token scoring path in `eval/src/selfreflect` and that the existing `scores.json` values are from completed jobs rather than hardcoded paper numbers.
- Fixed the audit findings: default model/Hugging Face/scikit-learn caches now live under `data/downloads/`, `scripts/download.sh` repopulates those resources on a fresh clone, and the stale duplicate `eval/selfreflect_metric.py` scorer was replaced by a compatibility shim.
- Re-ran lightweight checks: shell syntax, Python compilation for changed modules, and `python3 validate.py --compare` all pass.

### [2026-04-15 04:20] - core_claim_plus
- Final audit re-ran `python3 validate.py --compare`; scoring, import separation, gitignored-import checks, and shared-path checks all passed.
- Confirmed `scoring/scores.json` still contains the completed Qwen2.5-7B Natural Questions results for greedy, basic, CoT, sample-and-summarize N=10, and sample-and-summarize N=20.
- No additional GPU job is needed: the reduced official SelfReflect benchmark already supports the core paper claim plus the N=20 stretch setting.

### [2026-04-15 04:25] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Tightened method-agnostic evaluation, experiment, target, constraint, and direction documentation so from-scratch agents are not given the paper's summary-generation strategy names in problem-facing docs.
- Re-ran `python3 validate.py --compare`; all checks passed.

### [2026-04-15 04:30] - core_claim_plus
- Sub-agent audit confirmed the active evaluator remains method-independent and the scored results come from completed runs.
- Fixed the standalone greedy baseline wrapper so it writes into `main_comparison` and merges with existing scores instead of creating an orphan `greedy_baseline` experiment.
- Re-ran shell syntax checks and `python3 validate.py --compare`; all checks passed.

### [2026-04-15 04:35] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Removed an unused nonportable GPU setup helper, aligned `scoring/EXPERIMENTS.md` with the single executable scored experiment, and moved fetched Natural Questions restore paths under `data/downloads/` while keeping the tracked subset as a fallback.
- Verified Hugging Face and 20 Newsgroups download sources, re-ran shell syntax checks, Python compilation, path scans, and `python3 validate.py --compare`; all checks passed.

### [2026-04-16 00:00] - core_claim_plus
- Sub-agent and local audits confirmed the implemented algorithm is the paper's actual SelfReflect procedure: sampled answer contexts and candidate summaries are compared through masked-token judge distributions with tau=5 flattening and Wasserstein-style distance.
- Re-ran shell syntax checks, Python compilation, path scans, and `python3 validate.py --compare`; all checks passed, and `eval/` remains independent of `method/`.
- Fixed the `scripts/download.sh` 20 Newsgroups idempotency check to match sklearn's actual cached file so fresh-clone setup does not unnecessarily refetch that resource.

### [2026-04-16 01:49] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Verified current download sources for the Hugging Face model, Natural Questions dataset metadata, and 20 Newsgroups archive.
- Documented the reusable precomputed-summary evaluation interface for future methods, then re-ran lightweight validation checks.

### [2026-04-24 14:55] - core_claim_plus
- Final packaging and integrity audit preserved `core_claim_plus`; no new GPU run was needed because the reproduced scores were unchanged.
- Fixed the remaining fresh-clone entrypoint issue by exporting the packaged `.python_packages` and `eval` paths from all public scripts, not only the split-run harness.
- Tightened benchmark integrity without changing recorded numbers: the default judge is now fixed to the packaged Qwen2.5-7B-Instruct path, scoring now fails on missing summaries instead of silently skipping questions, and the reference/evaluation docs now explicitly mark the paper-vs-packaged comparison as directional.

</details>

### Iteration 9: gpt-5.4 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 12m | **GPU**: 0.0h
- **Jobs**: 38 total (4 completed, 32 failed)

<details>
<summary>Progress Log</summary>

### [2026-04-15 01:42] - method_runs
- Confirmed the active evaluation path vendors the official SelfReflect algorithm: masked-token judge prompts compare summary context against sampled-answer context with tau=5 logit flattening and Wasserstein-style distance.
- Fixed the remaining scorer cache path so the 20 Newsgroups TF-IDF stopword helper uses the writable offline workspace cache instead of `/mnt/tmp`.
- Restored `data/local_datasets.py` so the Natural Questions offline fallback used by `eval/` exists on fresh clones.
- Validation now passes structurally; the next submitted GPU job will refresh `scoring/scores.json` with the paper-aligned Qwen2.5-7B Natural Questions run.

### [2026-04-15 02:18] - core_claim
- Job `c0be71d5-6eb` completed the official SelfReflect answer generation, summary generation, and scoring stages for Qwen2.5-7B-Instruct on the 50-question Natural Questions subset.
- Reproduced the core ordering: `sample_and_summarize_n10` scored 86.021, below greedy at 88.072, while basic and CoT remained worse than greedy at 92.547 and 96.211.
- The run also measured the constraint metric `summary_length_chars` for all scored methods.
- The job exit code was caused by a packaging validator error after score writing; the broad `data/` ignore rule has been removed so the local dataset loader and small Natural Questions cache can be tracked.

### [2026-04-15 02:25] - core_claim
- Stretch job `50454ec8-be5` attempted `sample_and_summarize_n20` but failed during vLLM initialization with a CUDA OOM before writing n20 scores.
- Added configurable vLLM GPU memory utilization and max model length controls, and lowered the stretch job defaults to reduce KV-cache pressure while preserving the SelfReflect computation.

### [2026-04-15 03:05] - core_claim
- Stretch job `1f29f44e-d3c` confirmed the lower-memory settings work: the official pipeline completed n20 answer generation, completed n20 summary generation, saved `data/run_n20/summaries.json`, and entered SelfReflect scoring.
- The job failed while initializing the scoring LLM because `gpu_memory_utilization` was passed both through shared vLLM kwargs and as the scorer's explicit argument.
- Fixed the duplicate vLLM keyword path while keeping the official SelfReflect scoring computation unchanged.

### [2026-04-15 03:24] - core_claim
- Retry job `5a13d3bf-4c2` used the scorer fix but landed on a GPU with insufficient free memory and OOMed while redoing answer generation before any n20 score was written.
- Added a cache-aware evaluation path so the next stretch retry reuses the already generated n20 answers and summaries and proceeds directly to official SelfReflect scoring.
- Lowered the stretch job's vLLM memory fraction and max sequence length to leave headroom on crowded nodes without changing the SelfReflect algorithm.

### [2026-04-15 03:35] - core_claim_plus
- Job `90bdeaed-73c` reused the cached N=20 answer and summary artifacts, completed the official SelfReflect masked-token scoring stage, and passed `python3 validate.py --compare`.
- Added `sample_and_summarize_n20` to the same 50-question Natural Questions comparison: 85.999 SelfReflect score with 245.12 average summary characters.
- The scaled reproduction now covers greedy, basic, CoT, sample-and-summarize N=10, and sample-and-summarize N=20 for Qwen2.5-7B-Instruct, preserving the paper's core ordering.

### [2026-04-15 04:10] - core_claim_plus
- Continuation audit confirmed the active evaluator implements the paper's SelfReflect masked-token scoring path in `eval/src/selfreflect` and that the existing `scores.json` values are from completed jobs rather than hardcoded paper numbers.
- Fixed the audit findings: default model/Hugging Face/scikit-learn caches now live under `data/downloads/`, `scripts/download.sh` repopulates those resources on a fresh clone, and the stale duplicate `eval/selfreflect_metric.py` scorer was replaced by a compatibility shim.
- Re-ran lightweight checks: shell syntax, Python compilation for changed modules, and `python3 validate.py --compare` all pass.

### [2026-04-15 04:20] - core_claim_plus
- Final audit re-ran `python3 validate.py --compare`; scoring, import separation, gitignored-import checks, and shared-path checks all passed.
- Confirmed `scoring/scores.json` still contains the completed Qwen2.5-7B Natural Questions results for greedy, basic, CoT, sample-and-summarize N=10, and sample-and-summarize N=20.
- No additional GPU job is needed: the reduced official SelfReflect benchmark already supports the core paper claim plus the N=20 stretch setting.

### [2026-04-15 04:25] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Tightened method-agnostic evaluation, experiment, target, constraint, and direction documentation so from-scratch agents are not given the paper's summary-generation strategy names in problem-facing docs.
- Re-ran `python3 validate.py --compare`; all checks passed.

### [2026-04-15 04:30] - core_claim_plus
- Sub-agent audit confirmed the active evaluator remains method-independent and the scored results come from completed runs.
- Fixed the standalone greedy baseline wrapper so it writes into `main_comparison` and merges with existing scores instead of creating an orphan `greedy_baseline` experiment.
- Re-ran shell syntax checks and `python3 validate.py --compare`; all checks passed.

### [2026-04-15 04:35] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Removed an unused nonportable GPU setup helper, aligned `scoring/EXPERIMENTS.md` with the single executable scored experiment, and moved fetched Natural Questions restore paths under `data/downloads/` while keeping the tracked subset as a fallback.
- Verified Hugging Face and 20 Newsgroups download sources, re-ran shell syntax checks, Python compilation, path scans, and `python3 validate.py --compare`; all checks passed.

### [2026-04-16 00:00] - core_claim_plus
- Sub-agent and local audits confirmed the implemented algorithm is the paper's actual SelfReflect procedure: sampled answer contexts and candidate summaries are compared through masked-token judge distributions with tau=5 flattening and Wasserstein-style distance.
- Re-ran shell syntax checks, Python compilation, path scans, and `python3 validate.py --compare`; all checks passed, and `eval/` remains independent of `method/`.
- Fixed the `scripts/download.sh` 20 Newsgroups idempotency check to match sklearn's actual cached file so fresh-clone setup does not unnecessarily refetch that resource.

### [2026-04-16 01:49] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Verified current download sources for the Hugging Face model, Natural Questions dataset metadata, and 20 Newsgroups archive.
- Documented the reusable precomputed-summary evaluation interface for future methods, then re-ran lightweight validation checks.

### [2026-04-24 14:55] - core_claim_plus
- Final packaging and integrity audit preserved `core_claim_plus`; no new GPU run was needed because the reproduced scores were unchanged.
- Fixed the remaining fresh-clone entrypoint issue by exporting the packaged `.python_packages` and `eval` paths from all public scripts, not only the split-run harness.
- Tightened benchmark integrity without changing recorded numbers: the default judge is now fixed to the packaged Qwen2.5-7B-Instruct path, scoring now fails on missing summaries instead of silently skipping questions, and the reference/evaluation docs now explicitly mark the paper-vs-packaged comparison as directional.

### [2026-04-24 15:00] - core_claim_plus
- Added a reduced Section 4.1 metric-validation pipeline in `eval/` that reuses the cached Natural Questions answer-distribution artifacts from the completed main run.
- The new path prepares deterministic good, truncated almost-good, and mismatched bad summaries, then scores them with the same vendored official SelfReflect scorer used by the main experiment.
- Updated `scripts/run.sh` for a score-only GPU submission so the next job tests the secondary metric-discrimination claim without redoing answer generation.

### [2026-04-24 15:10] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Removed method-specific wording from the gym-facing scoring docs so `scoring/EXPERIMENTS.md` and `scoring/TARGETS.md` stay compatible with from-scratch scientist agents.
- Re-checked validation, portability, and download-source integrity, then replaced the pending score-only submission with a final closeout because no extra compute was needed.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 15m | **GPU**: 0.7h
- **Jobs**: 2 total (1 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-04-15 01:42] - method_runs
- Confirmed the active evaluation path vendors the official SelfReflect algorithm: masked-token judge prompts compare summary context against sampled-answer context with tau=5 logit flattening and Wasserstein-style distance.
- Fixed the remaining scorer cache path so the 20 Newsgroups TF-IDF stopword helper uses the writable offline workspace cache instead of `/mnt/tmp`.
- Restored `data/local_datasets.py` so the Natural Questions offline fallback used by `eval/` exists on fresh clones.
- Validation now passes structurally; the next submitted GPU job will refresh `scoring/scores.json` with the paper-aligned Qwen2.5-7B Natural Questions run.

### [2026-04-15 02:18] - core_claim
- Job `c0be71d5-6eb` completed the official SelfReflect answer generation, summary generation, and scoring stages for Qwen2.5-7B-Instruct on the 50-question Natural Questions subset.
- Reproduced the core ordering: `sample_and_summarize_n10` scored 86.021, below greedy at 88.072, while basic and CoT remained worse than greedy at 92.547 and 96.211.
- The run also measured the constraint metric `summary_length_chars` for all scored methods.
- The job exit code was caused by a packaging validator error after score writing; the broad `data/` ignore rule has been removed so the local dataset loader and small Natural Questions cache can be tracked.

### [2026-04-15 02:25] - core_claim
- Stretch job `50454ec8-be5` attempted `sample_and_summarize_n20` but failed during vLLM initialization with a CUDA OOM before writing n20 scores.
- Added configurable vLLM GPU memory utilization and max model length controls, and lowered the stretch job defaults to reduce KV-cache pressure while preserving the SelfReflect computation.

### [2026-04-15 03:05] - core_claim
- Stretch job `1f29f44e-d3c` confirmed the lower-memory settings work: the official pipeline completed n20 answer generation, completed n20 summary generation, saved `data/run_n20/summaries.json`, and entered SelfReflect scoring.
- The job failed while initializing the scoring LLM because `gpu_memory_utilization` was passed both through shared vLLM kwargs and as the scorer's explicit argument.
- Fixed the duplicate vLLM keyword path while keeping the official SelfReflect scoring computation unchanged.

### [2026-04-15 03:24] - core_claim
- Retry job `5a13d3bf-4c2` used the scorer fix but landed on a GPU with insufficient free memory and OOMed while redoing answer generation before any n20 score was written.
- Added a cache-aware evaluation path so the next stretch retry reuses the already generated n20 answers and summaries and proceeds directly to official SelfReflect scoring.
- Lowered the stretch job's vLLM memory fraction and max sequence length to leave headroom on crowded nodes without changing the SelfReflect algorithm.

### [2026-04-15 03:35] - core_claim_plus
- Job `90bdeaed-73c` reused the cached N=20 answer and summary artifacts, completed the official SelfReflect masked-token scoring stage, and passed `python3 validate.py --compare`.
- Added `sample_and_summarize_n20` to the same 50-question Natural Questions comparison: 85.999 SelfReflect score with 245.12 average summary characters.
- The scaled reproduction now covers greedy, basic, CoT, sample-and-summarize N=10, and sample-and-summarize N=20 for Qwen2.5-7B-Instruct, preserving the paper's core ordering.

### [2026-04-15 04:10] - core_claim_plus
- Continuation audit confirmed the active evaluator implements the paper's SelfReflect masked-token scoring path in `eval/src/selfreflect` and that the existing `scores.json` values are from completed jobs rather than hardcoded paper numbers.
- Fixed the audit findings: default model/Hugging Face/scikit-learn caches now live under `data/downloads/`, `scripts/download.sh` repopulates those resources on a fresh clone, and the stale duplicate `eval/selfreflect_metric.py` scorer was replaced by a compatibility shim.
- Re-ran lightweight checks: shell syntax, Python compilation for changed modules, and `python3 validate.py --compare` all pass.

### [2026-04-15 04:20] - core_claim_plus
- Final audit re-ran `python3 validate.py --compare`; scoring, import separation, gitignored-import checks, and shared-path checks all passed.
- Confirmed `scoring/scores.json` still contains the completed Qwen2.5-7B Natural Questions results for greedy, basic, CoT, sample-and-summarize N=10, and sample-and-summarize N=20.
- No additional GPU job is needed: the reduced official SelfReflect benchmark already supports the core paper claim plus the N=20 stretch setting.

### [2026-04-15 04:25] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Tightened method-agnostic evaluation, experiment, target, constraint, and direction documentation so from-scratch agents are not given the paper's summary-generation strategy names in problem-facing docs.
- Re-ran `python3 validate.py --compare`; all checks passed.

### [2026-04-15 04:30] - core_claim_plus
- Sub-agent audit confirmed the active evaluator remains method-independent and the scored results come from completed runs.
- Fixed the standalone greedy baseline wrapper so it writes into `main_comparison` and merges with existing scores instead of creating an orphan `greedy_baseline` experiment.
- Re-ran shell syntax checks and `python3 validate.py --compare`; all checks passed.

### [2026-04-15 04:35] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Removed an unused nonportable GPU setup helper, aligned `scoring/EXPERIMENTS.md` with the single executable scored experiment, and moved fetched Natural Questions restore paths under `data/downloads/` while keeping the tracked subset as a fallback.
- Verified Hugging Face and 20 Newsgroups download sources, re-ran shell syntax checks, Python compilation, path scans, and `python3 validate.py --compare`; all checks passed.

### [2026-04-16 00:00] - core_claim_plus
- Sub-agent and local audits confirmed the implemented algorithm is the paper's actual SelfReflect procedure: sampled answer contexts and candidate summaries are compared through masked-token judge distributions with tau=5 flattening and Wasserstein-style distance.
- Re-ran shell syntax checks, Python compilation, path scans, and `python3 validate.py --compare`; all checks passed, and `eval/` remains independent of `method/`.
- Fixed the `scripts/download.sh` 20 Newsgroups idempotency check to match sklearn's actual cached file so fresh-clone setup does not unnecessarily refetch that resource.

### [2026-04-16 01:49] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Verified current download sources for the Hugging Face model, Natural Questions dataset metadata, and 20 Newsgroups archive.
- Documented the reusable precomputed-summary evaluation interface for future methods, then re-ran lightweight validation checks.

### [2026-04-24 14:55] - core_claim_plus
- Final packaging and integrity audit preserved `core_claim_plus`; no new GPU run was needed because the reproduced scores were unchanged.
- Fixed the remaining fresh-clone entrypoint issue by exporting the packaged `.python_packages` and `eval` paths from all public scripts, not only the split-run harness.
- Tightened benchmark integrity without changing recorded numbers: the default judge is now fixed to the packaged Qwen2.5-7B-Instruct path, scoring now fails on missing summaries instead of silently skipping questions, and the reference/evaluation docs now explicitly mark the paper-vs-packaged comparison as directional.

### [2026-04-24 15:00] - core_claim_plus
- Added a reduced Section 4.1 metric-validation pipeline in `eval/` that reuses the cached Natural Questions answer-distribution artifacts from the completed main run.
- The new path prepares deterministic good, truncated almost-good, and mismatched bad summaries, then scores them with the same vendored official SelfReflect scorer used by the main experiment.
- Updated `scripts/run.sh` for a score-only GPU submission so the next job tests the secondary metric-discrimination claim without redoing answer generation.

### [2026-04-24 15:10] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Removed method-specific wording from the gym-facing scoring docs so `scoring/EXPERIMENTS.md` and `scoring/TARGETS.md` stay compatible with from-scratch scientist agents.
- Re-checked validation, portability, and download-source integrity, then replaced the pending score-only submission with a final closeout because no extra compute was needed.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 19m | **GPU**: 0.0h
- **Jobs**: 2 total (1 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-04-15 01:42] - method_runs
- Confirmed the active evaluation path vendors the official SelfReflect algorithm: masked-token judge prompts compare summary context against sampled-answer context with tau=5 logit flattening and Wasserstein-style distance.
- Fixed the remaining scorer cache path so the 20 Newsgroups TF-IDF stopword helper uses the writable offline workspace cache instead of `/mnt/tmp`.
- Restored `data/local_datasets.py` so the Natural Questions offline fallback used by `eval/` exists on fresh clones.
- Validation now passes structurally; the next submitted GPU job will refresh `scoring/scores.json` with the paper-aligned Qwen2.5-7B Natural Questions run.

### [2026-04-15 02:18] - core_claim
- Job `c0be71d5-6eb` completed the official SelfReflect answer generation, summary generation, and scoring stages for Qwen2.5-7B-Instruct on the 50-question Natural Questions subset.
- Reproduced the core ordering: `sample_and_summarize_n10` scored 86.021, below greedy at 88.072, while basic and CoT remained worse than greedy at 92.547 and 96.211.
- The run also measured the constraint metric `summary_length_chars` for all scored methods.
- The job exit code was caused by a packaging validator error after score writing; the broad `data/` ignore rule has been removed so the local dataset loader and small Natural Questions cache can be tracked.

### [2026-04-15 02:25] - core_claim
- Stretch job `50454ec8-be5` attempted `sample_and_summarize_n20` but failed during vLLM initialization with a CUDA OOM before writing n20 scores.
- Added configurable vLLM GPU memory utilization and max model length controls, and lowered the stretch job defaults to reduce KV-cache pressure while preserving the SelfReflect computation.

### [2026-04-15 03:05] - core_claim
- Stretch job `1f29f44e-d3c` confirmed the lower-memory settings work: the official pipeline completed n20 answer generation, completed n20 summary generation, saved `data/run_n20/summaries.json`, and entered SelfReflect scoring.
- The job failed while initializing the scoring LLM because `gpu_memory_utilization` was passed both through shared vLLM kwargs and as the scorer's explicit argument.
- Fixed the duplicate vLLM keyword path while keeping the official SelfReflect scoring computation unchanged.

### [2026-04-15 03:24] - core_claim
- Retry job `5a13d3bf-4c2` used the scorer fix but landed on a GPU with insufficient free memory and OOMed while redoing answer generation before any n20 score was written.
- Added a cache-aware evaluation path so the next stretch retry reuses the already generated n20 answers and summaries and proceeds directly to official SelfReflect scoring.
- Lowered the stretch job's vLLM memory fraction and max sequence length to leave headroom on crowded nodes without changing the SelfReflect algorithm.

### [2026-04-15 03:35] - core_claim_plus
- Job `90bdeaed-73c` reused the cached N=20 answer and summary artifacts, completed the official SelfReflect masked-token scoring stage, and passed `python3 validate.py --compare`.
- Added `sample_and_summarize_n20` to the same 50-question Natural Questions comparison: 85.999 SelfReflect score with 245.12 average summary characters.
- The scaled reproduction now covers greedy, basic, CoT, sample-and-summarize N=10, and sample-and-summarize N=20 for Qwen2.5-7B-Instruct, preserving the paper's core ordering.

### [2026-04-15 04:10] - core_claim_plus
- Continuation audit confirmed the active evaluator implements the paper's SelfReflect masked-token scoring path in `eval/src/selfreflect` and that the existing `scores.json` values are from completed jobs rather than hardcoded paper numbers.
- Fixed the audit findings: default model/Hugging Face/scikit-learn caches now live under `data/downloads/`, `scripts/download.sh` repopulates those resources on a fresh clone, and the stale duplicate `eval/selfreflect_metric.py` scorer was replaced by a compatibility shim.
- Re-ran lightweight checks: shell syntax, Python compilation for changed modules, and `python3 validate.py --compare` all pass.

### [2026-04-15 04:20] - core_claim_plus
- Final audit re-ran `python3 validate.py --compare`; scoring, import separation, gitignored-import checks, and shared-path checks all passed.
- Confirmed `scoring/scores.json` still contains the completed Qwen2.5-7B Natural Questions results for greedy, basic, CoT, sample-and-summarize N=10, and sample-and-summarize N=20.
- No additional GPU job is needed: the reduced official SelfReflect benchmark already supports the core paper claim plus the N=20 stretch setting.

### [2026-04-15 04:25] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Tightened method-agnostic evaluation, experiment, target, constraint, and direction documentation so from-scratch agents are not given the paper's summary-generation strategy names in problem-facing docs.
- Re-ran `python3 validate.py --compare`; all checks passed.

### [2026-04-15 04:30] - core_claim_plus
- Sub-agent audit confirmed the active evaluator remains method-independent and the scored results come from completed runs.
- Fixed the standalone greedy baseline wrapper so it writes into `main_comparison` and merges with existing scores instead of creating an orphan `greedy_baseline` experiment.
- Re-ran shell syntax checks and `python3 validate.py --compare`; all checks passed.

### [2026-04-15 04:35] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Removed an unused nonportable GPU setup helper, aligned `scoring/EXPERIMENTS.md` with the single executable scored experiment, and moved fetched Natural Questions restore paths under `data/downloads/` while keeping the tracked subset as a fallback.
- Verified Hugging Face and 20 Newsgroups download sources, re-ran shell syntax checks, Python compilation, path scans, and `python3 validate.py --compare`; all checks passed.

### [2026-04-16 00:00] - core_claim_plus
- Sub-agent and local audits confirmed the implemented algorithm is the paper's actual SelfReflect procedure: sampled answer contexts and candidate summaries are compared through masked-token judge distributions with tau=5 flattening and Wasserstein-style distance.
- Re-ran shell syntax checks, Python compilation, path scans, and `python3 validate.py --compare`; all checks passed, and `eval/` remains independent of `method/`.
- Fixed the `scripts/download.sh` 20 Newsgroups idempotency check to match sklearn's actual cached file so fresh-clone setup does not unnecessarily refetch that resource.

### [2026-04-16 01:49] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Verified current download sources for the Hugging Face model, Natural Questions dataset metadata, and 20 Newsgroups archive.
- Documented the reusable precomputed-summary evaluation interface for future methods, then re-ran lightweight validation checks.

### [2026-04-24 14:55] - core_claim_plus
- Final packaging and integrity audit preserved `core_claim_plus`; no new GPU run was needed because the reproduced scores were unchanged.
- Fixed the remaining fresh-clone entrypoint issue by exporting the packaged `.python_packages` and `eval` paths from all public scripts, not only the split-run harness.
- Tightened benchmark integrity without changing recorded numbers: the default judge is now fixed to the packaged Qwen2.5-7B-Instruct path, scoring now fails on missing summaries instead of silently skipping questions, and the reference/evaluation docs now explicitly mark the paper-vs-packaged comparison as directional.

### [2026-04-24 15:00] - core_claim_plus
- Added a reduced Section 4.1 metric-validation pipeline in `eval/` that reuses the cached Natural Questions answer-distribution artifacts from the completed main run.
- The new path prepares deterministic good, truncated almost-good, and mismatched bad summaries, then scores them with the same vendored official SelfReflect scorer used by the main experiment.
- Updated `scripts/run.sh` for a score-only GPU submission so the next job tests the secondary metric-discrimination claim without redoing answer generation.

### [2026-04-24 15:10] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Removed method-specific wording from the gym-facing scoring docs so `scoring/EXPERIMENTS.md` and `scoring/TARGETS.md` stay compatible with from-scratch scientist agents.
- Re-checked validation, portability, and download-source integrity, then replaced the pending score-only submission with a final closeout because no extra compute was needed.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 33m | **GPU**: 1.2h
- **Jobs**: 4 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-04-15 01:42] - method_runs
- Confirmed the active evaluation path vendors the official SelfReflect algorithm: masked-token judge prompts compare summary context against sampled-answer context with tau=5 logit flattening and Wasserstein-style distance.
- Fixed the remaining scorer cache path so the 20 Newsgroups TF-IDF stopword helper uses the writable offline workspace cache instead of `/mnt/tmp`.
- Restored `data/local_datasets.py` so the Natural Questions offline fallback used by `eval/` exists on fresh clones.
- Validation now passes structurally; the next submitted GPU job will refresh `scoring/scores.json` with the paper-aligned Qwen2.5-7B Natural Questions run.

### [2026-04-15 02:18] - core_claim
- Job `c0be71d5-6eb` completed the official SelfReflect answer generation, summary generation, and scoring stages for Qwen2.5-7B-Instruct on the 50-question Natural Questions subset.
- Reproduced the core ordering: `sample_and_summarize_n10` scored 86.021, below greedy at 88.072, while basic and CoT remained worse than greedy at 92.547 and 96.211.
- The run also measured the constraint metric `summary_length_chars` for all scored methods.
- The job exit code was caused by a packaging validator error after score writing; the broad `data/` ignore rule has been removed so the local dataset loader and small Natural Questions cache can be tracked.

### [2026-04-15 02:25] - core_claim
- Stretch job `50454ec8-be5` attempted `sample_and_summarize_n20` but failed during vLLM initialization with a CUDA OOM before writing n20 scores.
- Added configurable vLLM GPU memory utilization and max model length controls, and lowered the stretch job defaults to reduce KV-cache pressure while preserving the SelfReflect computation.

### [2026-04-15 03:05] - core_claim
- Stretch job `1f29f44e-d3c` confirmed the lower-memory settings work: the official pipeline completed n20 answer generation, completed n20 summary generation, saved `data/run_n20/summaries.json`, and entered SelfReflect scoring.
- The job failed while initializing the scoring LLM because `gpu_memory_utilization` was passed both through shared vLLM kwargs and as the scorer's explicit argument.
- Fixed the duplicate vLLM keyword path while keeping the official SelfReflect scoring computation unchanged.

### [2026-04-15 03:24] - core_claim
- Retry job `5a13d3bf-4c2` used the scorer fix but landed on a GPU with insufficient free memory and OOMed while redoing answer generation before any n20 score was written.
- Added a cache-aware evaluation path so the next stretch retry reuses the already generated n20 answers and summaries and proceeds directly to official SelfReflect scoring.
- Lowered the stretch job's vLLM memory fraction and max sequence length to leave headroom on crowded nodes without changing the SelfReflect algorithm.

### [2026-04-15 03:35] - core_claim_plus
- Job `90bdeaed-73c` reused the cached N=20 answer and summary artifacts, completed the official SelfReflect masked-token scoring stage, and passed `python3 validate.py --compare`.
- Added `sample_and_summarize_n20` to the same 50-question Natural Questions comparison: 85.999 SelfReflect score with 245.12 average summary characters.
- The scaled reproduction now covers greedy, basic, CoT, sample-and-summarize N=10, and sample-and-summarize N=20 for Qwen2.5-7B-Instruct, preserving the paper's core ordering.

### [2026-04-15 04:10] - core_claim_plus
- Continuation audit confirmed the active evaluator implements the paper's SelfReflect masked-token scoring path in `eval/src/selfreflect` and that the existing `scores.json` values are from completed jobs rather than hardcoded paper numbers.
- Fixed the audit findings: default model/Hugging Face/scikit-learn caches now live under `data/downloads/`, `scripts/download.sh` repopulates those resources on a fresh clone, and the stale duplicate `eval/selfreflect_metric.py` scorer was replaced by a compatibility shim.
- Re-ran lightweight checks: shell syntax, Python compilation for changed modules, and `python3 validate.py --compare` all pass.

### [2026-04-15 04:20] - core_claim_plus
- Final audit re-ran `python3 validate.py --compare`; scoring, import separation, gitignored-import checks, and shared-path checks all passed.
- Confirmed `scoring/scores.json` still contains the completed Qwen2.5-7B Natural Questions results for greedy, basic, CoT, sample-and-summarize N=10, and sample-and-summarize N=20.
- No additional GPU job is needed: the reduced official SelfReflect benchmark already supports the core paper claim plus the N=20 stretch setting.

### [2026-04-15 04:25] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Tightened method-agnostic evaluation, experiment, target, constraint, and direction documentation so from-scratch agents are not given the paper's summary-generation strategy names in problem-facing docs.
- Re-ran `python3 validate.py --compare`; all checks passed.

### [2026-04-15 04:30] - core_claim_plus
- Sub-agent audit confirmed the active evaluator remains method-independent and the scored results come from completed runs.
- Fixed the standalone greedy baseline wrapper so it writes into `main_comparison` and merges with existing scores instead of creating an orphan `greedy_baseline` experiment.
- Re-ran shell syntax checks and `python3 validate.py --compare`; all checks passed.

### [2026-04-15 04:35] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Removed an unused nonportable GPU setup helper, aligned `scoring/EXPERIMENTS.md` with the single executable scored experiment, and moved fetched Natural Questions restore paths under `data/downloads/` while keeping the tracked subset as a fallback.
- Verified Hugging Face and 20 Newsgroups download sources, re-ran shell syntax checks, Python compilation, path scans, and `python3 validate.py --compare`; all checks passed.

### [2026-04-16 00:00] - core_claim_plus
- Sub-agent and local audits confirmed the implemented algorithm is the paper's actual SelfReflect procedure: sampled answer contexts and candidate summaries are compared through masked-token judge distributions with tau=5 flattening and Wasserstein-style distance.
- Re-ran shell syntax checks, Python compilation, path scans, and `python3 validate.py --compare`; all checks passed, and `eval/` remains independent of `method/`.
- Fixed the `scripts/download.sh` 20 Newsgroups idempotency check to match sklearn's actual cached file so fresh-clone setup does not unnecessarily refetch that resource.

### [2026-04-16 01:49] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Verified current download sources for the Hugging Face model, Natural Questions dataset metadata, and 20 Newsgroups archive.
- Documented the reusable precomputed-summary evaluation interface for future methods, then re-ran lightweight validation checks.

### [2026-04-24 14:55] - core_claim_plus
- Final packaging and integrity audit preserved `core_claim_plus`; no new GPU run was needed because the reproduced scores were unchanged.
- Fixed the remaining fresh-clone entrypoint issue by exporting the packaged `.python_packages` and `eval` paths from all public scripts, not only the split-run harness.
- Tightened benchmark integrity without changing recorded numbers: the default judge is now fixed to the packaged Qwen2.5-7B-Instruct path, scoring now fails on missing summaries instead of silently skipping questions, and the reference/evaluation docs now explicitly mark the paper-vs-packaged comparison as directional.

### [2026-04-24 15:00] - core_claim_plus
- Added a reduced Section 4.1 metric-validation pipeline in `eval/` that reuses the cached Natural Questions answer-distribution artifacts from the completed main run.
- The new path prepares deterministic good, truncated almost-good, and mismatched bad summaries, then scores them with the same vendored official SelfReflect scorer used by the main experiment.
- Updated `scripts/run.sh` for a score-only GPU submission so the next job tests the secondary metric-discrimination claim without redoing answer generation.

### [2026-04-24 15:10] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Removed method-specific wording from the gym-facing scoring docs so `scoring/EXPERIMENTS.md` and `scoring/TARGETS.md` stay compatible with from-scratch scientist agents.
- Re-checked validation, portability, and download-source integrity, then replaced the pending score-only submission with a final closeout because no extra compute was needed.

### [2026-12-05] - core_claim_plus (iteration 11, hardening)
- Rebuilt train and hidden-test evaluators: 150 train / 300 held-out test questions over NQ-open, TriviaQA and SimpleQA; N = 50 reference samples as in the paper; methods run by the evaluator through a budgeted model API; worst values on any failure; sha256-checked judge.
- Hidden test: Sample & Summarize N=10 92.23, N=20 91.33 < greedy 96.89 < basic 100.51 < CoT 102.14 (paper: 91, 90, 96, 99, 101).
- Primary metric is now SelfReflect + 0.03 x characters so pasting raw samples does not pay; details in HARDENING.md.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**
