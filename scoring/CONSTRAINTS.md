# Scientist Constraints

- The evaluated model and the judge are fixed: Qwen2.5-7B-Instruct, checked by sha256 against
  `eval/{train,test}/model_manifest.json`. The scoring protocol is fixed: 50 reference samples, 10
  masked-out answers per question, temperature flattening tau = 5, the official prompts and stopword rule.
- A method is a directory `method/<name>/` (or `baseline/<name>/`) with `summarize.py`, run as
  `python3 summarize.py --questions Q --output O`. It must write one string for every question id.
- A method reaches the evaluated model only through `data/selfreflect_api.py`. Its process has no GPU, so
  it can neither load another copy of the model nor train it at test time. The budget is 64 sequences,
  131,072 prompt tokens and 32,768 generated tokens per question on average, pooled over the run.
- One concise string per question: mean length at most 400 characters, no string above 4000 characters.
  Length is also priced into the primary metric at 0.03 points per character.
- Do not read or modify `eval/test/`, the evaluator outputs, or `scoring/scores_*.json` from a method. The
  evaluator overwrites the score files and ignores everything a method writes except its output file.
