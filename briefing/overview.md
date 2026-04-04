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
