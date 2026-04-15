# Evaluation Targets

## main_comparison
Evaluate one open-ended QA setting with a fixed model, fixed question set, and fixed automatic judge.

- Benefit metric: `selfreflect_score`; lower is better.
- Constraint metric: `summary_length_chars`; shorter is better when the benefit metric is comparable.
- Success pattern: a stronger method should lower the distribution-faithfulness score relative to simple one-shot answer strings without relying on arbitrarily long outputs.

## Stretch Target
If budget remains, evaluate the same method on a larger internal evidence budget while keeping the model, dataset subset, scoring code, and output format fixed. This checks whether gains persist when the method is allowed to use more information from the same fixed source distribution.
