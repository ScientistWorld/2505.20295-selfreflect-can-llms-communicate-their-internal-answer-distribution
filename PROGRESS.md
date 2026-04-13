# Progress

## What Works

- A reduced SelfReflect pipeline has already run end-to-end on GPU and produced valid `scores.json`.
- The official Apple codebase is now cloned in `method/ml-selfreflect`.
- The official SelfReflect implementation has been vendored into `eval/src/selfreflect` so evaluation no longer depends on `method/`.
- The workspace scoring contract now includes both the benefit metric `selfreflect_score` and the constraint metric `summary_length_chars`.
- The environment files now install real dependencies instead of only probing for them.

## Current Status

Current defensible milestone remains `method_runs`.

Reason:
- The older run used a reduced local implementation and a 1.5B model, so it is useful evidence that the pipeline works but not yet the cleanest paper-aligned `core_claim`.
- The next run is configured to use `Qwen2.5-7B-Instruct` on Natural Questions with the official pipeline and `N=M=10`.

## Latest Measured Results

Legacy reduced run on Natural Questions subset, `Qwen2.5-1.5B-Instruct`, 30 questions:

| method | selfreflect_score |
| --- | ---: |
| greedy | 117.798 |
| basic | 113.369 |
| sample_and_summarize_n10 | 108.451 |

These numbers support the expected ordering, but they come from the reduced pipeline and therefore are treated as `method_runs` evidence rather than the claimed paper-aligned result.

## Deviations Still Pending Validation

- Paper setting uses `Qwen2.5-7B-Instruct`; the old run used `Qwen2.5-1.5B-Instruct`.
- Paper uses the released pipeline; the old run used a local approximation.
- Paper uses open-ended QA datasets from Section 5; the next run is aligned to Natural Questions using a locally cached question file.

## Next Step

Submit a GPU job that:
- downloads or verifies `Qwen2.5-7B-Instruct`
- verifies the cached Natural Questions question file exists
- runs `scripts/run.sh`
- refreshes `scoring/scores.json`

If `sample_and_summarize_n10 < greedy` and `basic` / `cot` do not beat `greedy`, the workspace can move to `core_claim`.
