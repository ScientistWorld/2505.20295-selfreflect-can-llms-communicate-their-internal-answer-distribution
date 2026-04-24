# Experiment Overview

## main_comparison

This is the executable gym target for the paper's main Section 5 claim.

It compares candidate systems that produce a single text answer for each open-ended question while preserving information about the answer distribution of one fixed language model. All candidates are evaluated on the same question subset, the same cached reference answers, the same judge model, and the same preprocessing.

The primary metric rewards closer predictive agreement with the reference answer distribution. The length metric is a constraint so that simply emitting much longer text is not treated as a free improvement. Lower values are better for both reported metrics.

## selfreflect_metric_validation

This is the executable reduced proxy for the paper's Section 4.1 discrimination study.

It reuses the same fixed Natural Questions answer distributions from the cached benchmark artifacts and compares three one-string summaries per question: one higher-quality candidate, one mildly degraded but still on-topic candidate, and one clearly wrong candidate. The reduced proxy instantiates these roles through deterministic perturbations of cached summaries so the comparison is reproducible and inexpensive to rerun.

The reported metrics are pairwise win rates: how often the better summary receives a lower SelfReflect score than the bad summary, and how often it receives a lower score than the truncated almost-good summary. Higher values are better.
