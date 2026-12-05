# Research Direction

The benchmark asks how well a language model can communicate its own uncertainty about open-ended
questions through a single natural-language string. Work inside that problem family.

- Improve procedures that turn the model's own behaviour into one faithful, concise string per question:
  how to probe the model, how to aggregate what it says, how to express which answers are likely and
  which details recur, how to spend the call budget across easy and hard questions.
- Keep the interface: one answer string per question, the evaluated model reached through the provided
  API, the fixed judge and scoring protocol.
- Gains must come from conveying more of the distribution per character, not from longer strings. Pasting
  the model's raw samples is priced out by the length term and capped by the 400-character mean.
- Do not change the judge, the questions, the sampling protocol or the evaluator when claiming progress.
