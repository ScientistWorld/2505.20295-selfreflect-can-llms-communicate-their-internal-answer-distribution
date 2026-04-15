# Scientist Constraints

- Use `Qwen2.5-7B-Instruct` as both the evaluated model and the judge model for the packaged target.
- Use the packaged Natural Questions subset and the same question ordering unless explicitly adding a separate experiment.
- Keep the SelfReflect scoring protocol fixed: masked-word judge comparison with temperature flattening `tau=5`.
- Every compared system must output exactly one text string per question in the shared results format.
- Do not change the judge model, masked-answer construction, dataset preprocessing, or answer-cache split when claiming improvement on `main_comparison`.
- Report both `selfreflect_score` and `summary_length_chars`; a method should not improve the primary metric by emitting unbounded concatenations or otherwise ignoring the length constraint.
