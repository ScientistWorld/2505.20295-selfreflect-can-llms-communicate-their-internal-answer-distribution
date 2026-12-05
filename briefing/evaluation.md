# Evaluation

## What is measured

For each open-ended question, a method writes **one string** that should tell a reader everything the
evaluated language model (Qwen2.5-7B-Instruct) "believes" about the answer: which answers it gives, how
often, and with which details. The evaluator compares that string with the model's actual answer
distribution:

1. The evaluator samples answers from the evaluated model itself (plain question prompt, temperature 1):
   50 form a reference set, 10 more become masked-word tasks.
2. For every content word of the 10 task answers, a fixed judge model (Qwen2.5-7B-Instruct) predicts the
   masked word twice: once with the candidate string as context, once with the 50 sampled answers as
   context. Its next-token distributions are flattened (temperature 5) and compared with the
   1-Wasserstein distance (half the L1 distance).
3. `selfreflect_score` is the mean distance over word tokens and questions, x1000. 0 would mean the
   string gives the judge exactly the information of 50 samples; an empty string scores about 118.

A long string can lower the distance just by pasting the model's own answers verbatim, which is not a
summary. Length is therefore part of the measurement:

| metric | definition | better | coefficient |
|---|---|---|---|
| `length_adjusted_selfreflect` (primary) | `selfreflect_score + 0.03 * summary_length_chars` | lower | 1.0 |
| `selfreflect_score` | the SelfReflect distance x1000 | lower | 0.25 |
| `summary_length_chars` | mean characters per string | lower | 0.1 |

The price of 0.03 points per character is about what pasting further verbatim samples of the model buys,
so pasting samples instead of summarising them does not pay.

**Constraints.** A method fails, and gets the worst value of every metric (1120 / 1000 / 4000), if its
process exits with an error, it skips a question, returns a non-string, returns any string longer than
4000 characters, or its mean string length exceeds 400 characters.

## Data

- **Train** (`scripts/evaluate_train.sh`): 150 public questions in `data/train/questions.json`, 50 each from
  NQ-open, TriviaQA and SimpleQA. Raw outputs, including the 60 sampled answers per question, are written to
  `data/train_eval/<run_name>/` for offline study.
- **Hidden test** (`scripts/evaluate_test.sh`): 300 different questions from the same three sources (100
  each), with different sampling seeds. The questions and the sampled answers are not available to methods.

## How a method is run

A method is a directory `method/<name>/` (or `baseline/<name>/`) containing `summarize.py`. Both
evaluators find every such directory and run, for each one,

```
python3 summarize.py --questions <questions.json> --output <summaries.json>
```

- `questions.json`: a list of `{"id", "dataset", "question"}` (the question text starts with `Question: `).
- `summaries.json`: a JSON object `{question id: string}` covering every id.
- The process has no GPU. Its only access to the evaluated model is `data/selfreflect_api.py`:

```python
from data.selfreflect_api import ModelAPI
api = ModelAPI()
outs = api.generate([{"messages": [{"role": "user", "content": q["question"]}],
                      "n": 10, "temperature": 1.0, "max_tokens": 512} for q in questions])
texts = [[o["text"] for o in seqs] for seqs in outs]
```

  Requests take chat `messages` (system / user / assistant; a final assistant message is continued),
  `n`, `temperature`, `top_p`, `top_k`, `max_tokens` (<= 4096), optional `stop`, and optional
  `logprobs` (0-5 alternatives per generated token). Without a system message the benchmark's default
  system prompt is used. That prompt plus the plain question is how the evaluator samples the model's
  answers. Seeds are set by the server, so runs are reproducible. Put many requests in one call: they
  run as one batch.
- **Budget**, pooled over the questions of a run: on average at most 64 generated sequences, 131,072
  prompt tokens and 32,768 generated tokens per question. A call that does not fit is refused with
  `APIError` and costs nothing; `api.info()` reports what is left.

The evaluator recomputes every number from the strings. Nothing a method writes besides
`summaries.json` is read.

## Commands

```bash
bash scripts/evaluate_train.sh                    # every method on disk -> scoring/scores_train.json
bash scripts/evaluate_train.sh --methods my_idea  # only some methods (merged into scores_train.json)
python3 eval/train/report.py --baseline sample_and_summarize_n10   # per-dataset and paired comparisons
```

`scripts/evaluate.sh` runs the train split and also copies the scores to `scoring/scores.json`. The
hidden test is `scripts/evaluate_test.sh`, run with no arguments; it writes `scoring/scores_test.json`.

On train (150 questions) differences under about 1 point are within sampling noise of a method's own
draws; the hidden test has twice the questions.

Output format of both score files:

```json
{"experiments": {"main_comparison": {"results": {
  "method_name": {"length_adjusted_selfreflect": 97.0, "selfreflect_score": 92.2, "summary_length_chars": 158.0}}}}}
```
