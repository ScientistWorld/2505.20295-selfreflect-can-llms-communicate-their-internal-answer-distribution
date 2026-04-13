# Evaluation Targets

## main_comparison
Reproduce the paper's Section 5 claim on one open-ended QA dataset with one open-weight model.

- Benefit metric: `selfreflect_score`
- Constraint metric: `summary_length_chars`
- Success pattern:
  - `sample_and_summarize_n10` should score lower than `greedy`
  - `basic` and `cot` should not reliably beat `greedy`

## Stretch Target
If budget remains, add `sample_and_summarize_n20` on the same setting to compare the N=10 and N=20 variants against the paper's Table 4 trend.
