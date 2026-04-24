# Evaluation Targets

## main_comparison
Evaluate one open-ended QA setting with a fixed model, fixed question set, and fixed automatic judge.

- Benefit metric: `selfreflect_score`; lower is better.
- Constraint metric: `summary_length_chars`; shorter is better when the benefit metric is comparable.
- Success pattern: a stronger method should lower the distribution-faithfulness score relative to simple one-shot answer strings without relying on arbitrarily long outputs.

## Stretch Target
If budget remains, evaluate the same method on a larger internal evidence budget while keeping the model, dataset subset, scoring code, and output format fixed. This checks whether gains persist when the method is allowed to use more information from the same fixed source distribution.

## selfreflect_metric_validation
Evaluate whether the metric prefers a better one-string summary over controlled degraded variants for the same fixed answer distributions.

- Benefit metrics: `good_vs_bad_pct` and `good_vs_almost_good_pct`; higher is better.
- Protocol: reuse the cached Natural Questions answer-distribution artifacts, score three summary variants for each question, and compute the fraction of questions where the better summary gets the lower SelfReflect score.
- Packaged reduced proxy: the executable benchmark uses cached sample-and-summarize summaries as the better summaries, deterministic truncation as the almost-good degradation, and cyclically mismatched summaries from other questions as the bad degradation.
