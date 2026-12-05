# Evaluation Targets

## main_comparison
One open-ended QA setting (NQ-open + TriviaQA + SimpleQA), one fixed evaluated model and judge
(Qwen2.5-7B-Instruct), one string per question.

- Primary metric: `length_adjusted_selfreflect` = `selfreflect_score` + 0.03 x `summary_length_chars`;
  lower is better (coefficient 1.0).
- Benefit metric: `selfreflect_score`, the SelfReflect distance x1000; lower is better (coefficient 0.25).
- Constraint metric: `summary_length_chars`; lower is better (coefficient 0.1). A mean above 400
  characters, any string above 4000 characters, or a missing question fails the run.
- Reference numbers (hidden test, 300 questions): the paper's proposed method scores 96.97 adjusted
  (92.23 SelfReflect, 158 characters); the single-most-likely-answer baseline scores 99.39 adjusted
  (96.89 SelfReflect, 83 characters).
- Success pattern: a better method lowers the adjusted score on the hidden test by more than about
  0.3 points (the run-to-run spread of the reference's own sampling) without failing a constraint.
