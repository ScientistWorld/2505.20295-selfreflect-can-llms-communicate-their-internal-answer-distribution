# Evaluation Targets

## Primary: selfreflect_score
The SelfReflect metric measures how faithfully a single summary string represents an LLM's internal distribution over possible answers. Lower scores indicate a more faithful summary.

- **Metric**: selfreflect_score (×10⁻³, lower is better)
- **How to measure**: SelfReflect score computed via masked-out word prediction (Section 3.2 of the paper). Compare judge LLM predictions given the summary vs. given the actual samples.

## Constraint: summary_length
Summaries should be reasonably concise. The paper reports lengths alongside SelfReflect scores to distinguish faithfulness from simple concatenation of all samples.

- **Metric**: character count of generated summary (informational, no hard bound)

## Ablation: greedy_as_baseline
The greedy (temperature-0) answer provides a strong baseline when the LLM's distribution is unimodal. Single-decoding methods must beat this baseline to demonstrate genuine self-reflection.

- **Metric**: selfreflect_score comparison: method_score < greedy_score
- **Failure mode**: If single-decoding methods score equal to or worse than greedy, the paper's core claim is reproduced.

## Ablation: sample_vs_single_decoding
Sample & Summarize (explicitly sampling multiple answers and feeding back to the LLM) should outperform all single-decoding methods (greedy, basic, CoT).

- **Metric**: selfreflect_score comparison: sample_and_summarize_score < all_single_decoding_scores
- **Failure mode**: If sample & summarize does not beat single-decoding, the method is broken.
