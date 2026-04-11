# Research Direction

## Research Problem
When an LLM is uncertain about a response, how can it communicate that uncertainty in a single string? The paper shows that current approaches (numerical percentages, verbal hedges) only communicate a single number alongside one answer string. The research question is whether an LLM can generate a single string that faithfully summarizes its entire internal distribution over possible answers — all options it considers plausible and their relative likelihoods.

## Core Contribution
The paper's core contribution is twofold: (1) the **SelfReflect metric**, an information-theoretic benchmark that quantifies how faithfully a single text summary represents an LLM's internal distribution over answer strings, and (2) the discovery that **LLMs cannot self-reflect without explicit sampling** — single-decoding methods fail, but explicitly sampling multiple answers and feeding them back enables faithful summaries.

The scientist must work on improving the **second contribution**: making LLMs generate more faithful self-reflective summaries. The SelfReflect metric itself is assumed to be fixed.

## Approach Scope
The scientist should focus on improving summary-generation methods for communicating LLM uncertainty. They may:

- Design new prompts or prompting strategies for single-decoding methods
- Improve the Sample & Summarize pipeline (e.g., different sample aggregation, better prompts)
- Explore fine-tuning approaches that teach the LLM to access its internal distribution
- Investigate whether model modifications (e.g., uncertainty-aware training) can improve self-reflection
- Experiment with different numbers of samples, temperatures, or decoding strategies
- Use the masked-out task results to diagnose which aspects of summaries are unfaithful

## Out of Bounds
- Replacing Qwen2.5-1.5B-Instruct with a different model. The paper evaluates 20+ models — the scientist must use the provided model.
- Using different QA datasets. The scientist must use GSM8K.
- Replacing the SelfReflect metric with a different evaluation method.
- Generating multiple strings per query instead of a single self-reflective summary.
- Any approach that requires user interaction or clarification mid-query.
- Reporting results on fewer than 50 questions.
