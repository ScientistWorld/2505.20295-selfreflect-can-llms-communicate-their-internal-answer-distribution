# SelfReflect: Can LLMs Communicate Their Internal Answer Distribution?

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2505.20295"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2505.20295-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2505.20295](https://arxiv.org/abs/2505.20295) |
|:---|:---|
| **Domain** | Large Language Models / Uncertainty Quantification |
| **TL;DR** | Introduces SelfReflect, an information-theoretic metric measuring how faithfully an LLM's text summary represents its internal answer distribution. Shows that LLMs cannot self-reflect on their uncertainties through prompting alone, but can do so when explicitly sampling and summarizing multiple outputs. |

## Summary

The paper addresses a fundamental question: can an LLM generate a single string that faithfully summarizes its entire internal distribution over possible answers? The authors develop **SelfReflect**, a metric based on masked-token prediction that measures whether a summary contains the same predictive information as the actual answer samples. The key finding is a **negative result**: modern LLMs cannot generate faithful self-reflective summaries through single-decoding strategies (greedy, basic prompting, chain-of-thought), regardless of prompting technique. However, a simple approach — **Sample & Summarize** (explicitly sampling multiple answers and feeding them back for summarization) — produces summaries that faithfully reflect the model's uncertainty. The metric is validated through interventional studies showing 98.77% discrimination accuracy on good vs. bad summaries and superior alignment with human judgments.

## Problem

When a large language model (LLM) is uncertain about a response, how can it communicate that uncertainty? Specifically, can an LLM generate a single string that faithfully summarizes its entire internal distribution over possible answers — all the options it considers plausible and their relative likelihoods?

## The paper's method

The paper introduces **SelfReflect**, an information-theoretic metric that measures how faithfully a single text summary represents an LLM's internal distribution over possible answers. The metric is grounded in the theory of predictive sufficiency: a good summary should contain the same information about future answers as the actual sample set.

## Key results of the paper

- **SelfReflect metric**: Discriminates good vs. bad summaries in 98.77% of cases, good vs. almost-good in 93.20% — significantly outperforming LM judges (47.32%), embedding distances, and optimal transport baselines
- **Core empirical finding**: All single-decoding methods (Greedy=96×10⁻³, Basic=99×10⁻³, CoT=101×10⁻³) perform worse than or equal to the greedy baseline on the SelfReflect score. Only Sample & Summarize (91×10⁻³ for N=10, 90×10⁻³ for N=20) outperforms the greedy baseline
- **Human alignment**: SelfReflect has the highest agreement with human raters (α=0.690) among all methods, approaching inter-human agreement (α=0.723)

## Run it

```bash
pip install sciworld
sw research 2505.20295 --mode innovate --agent claude-code
sw evaluate 2505.20295
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

