# Design Notes (current gym, after the iteration-11 hardening)

See `HARDENING.md` for the audit numbers behind each decision.

- **Task.** One string per question that communicates Qwen2.5-7B-Instruct's own answer distribution
  (paper Section 5). Experiment `main_comparison`, weight 1.0.
- **Methods are code.** `method/<name>/summarize.py` or `baseline/<name>/summarize.py`, run by the evaluator
  as `python3 summarize.py --questions Q --output O`. Reference: `method/sample_and_summarize_n10` (paper's
  Sample & Summarize, N = 10); also `sample_and_summarize_n20`; baselines `greedy`, `basic`, `cot`. Prompts
  are the official ones (`method/ml-selfreflect/` is the vendored official repository, kept for reference).
- **Model access.** The method process has no GPU; `data/selfreflect_api.py` talks to the evaluator's vLLM
  engine over an inherited socket with a pooled budget (`eval/*/llm_api.py`). This keeps the evaluated
  model fixed, makes runs reproducible (server-side seeds) and stops private search with the metric.
- **Split.** Train: 150 public questions (`data/train/questions.json`). Hidden test: 300 disjoint questions
  (`eval/test/questions.json`), 100 each NQ-open / TriviaQA / SimpleQA, drawn once by
  `eval/test/build_questions.py` from the files `scripts/download.sh` fetches. Different seeds per split.
- **Metric.** Official SelfReflect, re-implemented single-process (`eval/*/selfreflect_judge.py`): N = 50
  reference samples (paper), M = 10 masked answers (paper App. B.2), tau = 5, judge = evaluated model,
  stopwords = precomputed official TF-IDF rule (`eval/*/stopwords.json`, `eval/train/build_stopwords.py`).
  Reference answers are sampled after all methods return. Primary scored metric:
  `length_adjusted_selfreflect` = SelfReflect + 0.03 x characters, because raw pasted samples lower
  SelfReflect without being a summary (paper Section 7). Mean length > 400 characters fails.
- **Integrity.** sha256 manifest for the judge; worst values written before anything runs and kept for any
  failure; `eval/train` and `eval/test` share no code; nothing a method writes besides its output is read.
- **Cost.** One GPU (H100 80GB): hidden test with the 5 reference methods about 14 minutes; train about
  8 minutes.
