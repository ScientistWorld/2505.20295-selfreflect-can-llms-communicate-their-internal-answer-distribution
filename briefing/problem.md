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
