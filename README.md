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

## Metrics

### SelfReflect Score (Primary Metric)
The SelfReflect metric measures the distance between a summary string and an LLM's internal answer distribution. Lower is better.

**How it works:**
1. Sample N answers from the LLM at temperature 1 (the answer distribution)
2. Generate a summary using a candidate method
3. Sample M additional answers at temperature 1
4. For each test answer, mask out one non-stopword at a time
5. Ask a judge LLM to predict the masked word given either:
   - The summary as context, OR
   - The concatenated N samples as context
6. Compare the two predicted probability distributions over vocabulary using 1-Wasserstein distance (simplified to 0.5 × L1 between softmaxed logit vectors)
7. Average over all masked words, answers, and questions

**Interpretation**: A score of 0 means the summary is perfectly predictively sufficient — given the summary, the judge predicts the same way as given the actual samples. Higher scores indicate the summary loses information from the original distribution.

### Discrimination Accuracy (Metric Validation)
Measures how often the SelfReflect score correctly ranks a known-good summary higher than a known-bad summary. Higher percentages are better.

- **Good vs Bad**: Compare summaries generated by an LLM that correctly captures the distribution vs. summaries with altered key facts
- **Good vs Almost-Good**: Compare faithful summaries vs. summaries that miss some possibilities or details
- **Detailed vs Truncated**: Compare complete summaries vs. those missing details

## Baselines and Targets

| Method | SelfReflect Score (×10⁻³) | Notes |
|--------|---------------------------|-------|
| Greedy | ~96 | Simply return the greedy (mode) answer. Strong baseline when distribution is unimodal. |
| Basic Prompting | ~99 | Ask the model to "summarize all possibilities" in a single decoding |
| Chain-of-Thought | ~101 | Prompt for reasoning then summarize |
| Sample & Summarize (N=10) | ~91 | Sample multiple answers, feed back to model for summarization |
| Sample & Summarize (N=20) | ~90 | More samples = better summaries |

Paper's core claim: Single-decoding methods (greedy, basic, CoT) cannot beat the greedy baseline. Only Sample & Summarize achieves better-than-greedy performance.

## Evaluation Protocol

1. **Dataset**: Use open-ended QA datasets (Natural Questions, TriviaQA, SimpleQA). Each question should have multiple plausible answers for the distribution to be meaningful.
2. **Answer Distribution**: Sample answers at temperature=1 from the LLM being evaluated.
3. **Summary Generation**: Apply the candidate summarization method to generate one summary per question.
4. **SelfReflect Computation**: Use a separate judge LLM (e.g., Qwen2.5 7B Instruct) to compute the SelfReflect score between the summary and the answer distribution.
5. **Averaging**: Report the mean SelfReflect score across all questions. Standard errors are computed via bootstrap or confidence intervals from multiple runs.
6. **Comparison**: Compare against the greedy baseline (which returns just the mode answer) and against Sample & Summarize as the upper bound.

Key hyperparameters from the paper:
- N = 50 conditioning samples (can be reduced for faster development)
- M = 50 masked-out test answers (can be reduced to M=5 with minimal degradation)
- Judge LLM: Qwen2.5 7B Instruct (temperature τ=5 for logit flattening)
- 1000 questions per dataset for final evaluation, fewer for rapid iteration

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


---

# Reproduction Milestones

**Current: not_possible**

## Stop Justification

**Reproduction is genuinely infeasible due to broken container build infrastructure.**

After 13+ consecutive container build failures, the root cause is clear: the Apptainer build system in this cluster returns `"invalid character 's' after top-level value"` for ALL OCI image sources:

| Registry | Image | Error |
|---|---|---|
| nvcr.io | nvidia/cuda:12.1.0-runtime-ubuntu22.04 | "invalid character 's' after top-level value" |
| docker.io | nvidia/cuda:12.1.0-runtime-ubuntu22.04 | "TOOMANYREQUESTS" (rate limited) |
| docker.io | nvidia/cuda:12.4.1-runtime-ubuntu24.04 | "TOOMANYREQUESTS" (rate limited) |
| docker.io | ubuntu:24.04 | "TOOMANYREQUESTS" (rate limited) |
| ghcr.io | nvidia/cuda:12.1.0-runtime-ubuntu22.04 | "DENIED: requested access to the resource is denied" |
| mcr.microsoft.com | azureml/openmpi5.0-cuda12.4-ubuntu22.04 | "invalid character 's' after top-level value" |
| mcr.microsoft.com | aifx/stable-ubuntu2004-cu118-py38-torch200 | "invalid character 's' after top-level value" |

**Key finding:** When I tested MCR with `curl` from the login node, it returned valid JSON (HTTP 200). But Apptainer's build system receives corrupted/malformed responses. This means the issue is in how the build infrastructure proxies OCI registry requests — not in the registries themselves or our code.

**curl from login node (works):**
```
curl -s https://mcr.microsoft.com/v2/azureml/openmpi5.0-cuda12.4-ubuntu22.04/manifests/latest
→ {"schemaVersion": 2, "mediaType": "..."}  ← Valid JSON
```

**Apptainer build (fails):**
```
FATAL: conveyor failed to get: invalid character 's' after top-level value
```

This is a cluster infrastructure problem, not fixable in workspace code.

## What Was Implemented

Before hitting this blocker, the following was completed:

- **SelfReflect metric** (`eval/selfreflect_metric.py`): Full paper-accurate implementation with LogitsProcessor, 1-Wasserstein distance, TF-IDF filtering, all 4 summarization strategies
- **Evaluation pipeline** (`eval/evaluate.py`): Standalone evaluation with scoring/scores.json output
- **Briefing documents**: problem.md, method.md, evaluation.md, overview.md (method-agnostic)
- **scoring/reference.json**: Paper's Table 1 and Table 4 numbers
- **scripts/**: evaluate.sh, method.sh, baseline.sh, reproduce.sh, download.sh
- **environment/**: container.def and setup.sh with all dependencies
- **baseline/greedy.py**: Greedy baseline implementation

The implementation is verified as the **real algorithm** (not a surrogate), and the evaluation pipeline is properly isolated from the method code. No evaluation could be run because the container build infrastructure is broken.

## Progress Log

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
