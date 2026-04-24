# Evaluation

## Primary Metric

The benchmark measures whether a single answer string faithfully represents a language model's answer distribution for an open-ended question. Lower scores are better.

For each question, the evaluator compares two sources of information about the same model distribution:

1. A candidate one-string summary produced by the method being evaluated.
2. A reference set of sampled answers from the evaluated model.

The evaluator then creates masked-word prediction tasks from additional sampled answers. A fixed judge model predicts each masked word twice: once with the candidate summary as context and once with the sampled-answer reference as context. The score is the average distance between those two predictive distributions across masked words, sampled answers, and questions.

A perfect summary would give the judge the same predictive information as the sampled-answer reference. Higher scores indicate that the summary omits, distorts, or overstates information about the answer distribution.

## Constraint Metric

`summary_length_chars` records the average number of characters in each method's summary. This is a constraint metric: methods should not improve the primary score merely by emitting very long transcripts or concatenating many raw samples. The metric is not the main objective, but it is part of the scoring contract so future methods preserve the single-string communication setting.

## Dataset And Model Protocol

- Use open-ended question-answering data from the packaged dataset cache.
- Evaluate the same fixed language model across all methods in a comparison.
- Use the same sampled-answer distribution for all candidate summaries in a run.
- Use the fixed judge model and fixed preprocessing configured in `scripts/evaluate.sh`. In the packaged benchmark this fixed judge is `Qwen2.5-7B-Instruct`, independent of the candidate summary generator.
- Report mean scores over all evaluated questions.

The packaged reproduction uses a reduced Natural Questions subset for cost reasons. Larger runs should keep the same protocol and increase the number of questions and sampled answers. The paper reference numbers in `scoring/reference.json` come from a three-dataset aggregate, so comparisons against the executable packaged target should be treated as directional rather than exact.

## Output Contract

`scripts/evaluate.sh` writes `scoring/scores.json` with this structure:

```json
{
  "experiments": {
    "main_comparison": {
      "results": {
        "method_name": {
          "selfreflect_score": 86.0,
          "summary_length_chars": 200.0
        }
      }
    }
  }
}
```

Future methods may use any implementation they want, provided they produce candidate summaries compatible with this evaluator and are scored under the same fixed protocol.

## Evaluating Precomputed Summaries

A future method does not need to use any bundled summary-generation code. To score a new method, place a `summaries.json` file in the chosen `--output_dir` and run `scripts/evaluate.sh` with `SELFREFLECT_REUSE_OUTPUTS=1`. If the same directory already contains `questions.json` and `test_answers.json`, those cached reference answers are reused; otherwise the evaluator regenerates the fixed reference-answer set before scoring the provided summaries.

The expected `summaries.json` format is a list of records, one per evaluated question:

```json
[
  {
    "question": "Question text",
    "summaries": {
      "candidate_summary": "One string produced by the method"
    }
  }
]
```

Use a stable summary key that also appears in the raw scores written by the scorer. The final `scoring/scores.json` entry will use that key after dropping a trailing `_summary` suffix.
