# Scientist Constraints

- Use `Qwen2.5-7B-Instruct` as the evaluated model and the judge model for the main claimed result.
- Use an open-ended QA dataset from the paper's setting. In this workspace the packaged target is Natural Questions.
- Keep the SelfReflect metric fixed: masked-word judge comparison with temperature flattening `tau=5`.
- Keep the paper's strategy family fixed: `greedy`, `basic`, `cot`, and `sample_and_summarize`.
- Keep `N=M` when using the official pipeline, because answers are generated in pairs and split evenly into conditioning and masked-out sets.
- Report both `selfreflect_score` and `summary_length_chars`; do not optimize score by outputting arbitrarily long concatenations.
