# Research Direction

The benchmark asks how well a language model can communicate uncertainty about open-ended answers through a single natural-language string. Work inside that problem family.

- Improve procedures for producing faithful single-string answer summaries under the fixed SelfReflect metric.
- Keep the output interface as one answer string per question; do not switch to scalar confidence scores, answer lists, probability tables, or multi-turn clarification.
- Keep the evaluation target fixed when claiming progress on this paper: same model, dataset subset, scoring protocol, and length constraint.
- Do not optimize by changing the judge, weakening the masked-answer comparison, or replacing the open-ended QA task with an easier benchmark.
