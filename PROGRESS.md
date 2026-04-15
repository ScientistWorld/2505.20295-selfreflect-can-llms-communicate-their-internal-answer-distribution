# Progress

## What Works

- A reduced SelfReflect pipeline has already run end-to-end on GPU and produced valid `scores.json`.
- The official Apple codebase is now cloned in `method/ml-selfreflect`.
- The official SelfReflect implementation has been vendored into `eval/src/selfreflect` so evaluation no longer depends on `method/`.
- The current implementation audit passed: the active path in `eval/src/selfreflect` follows the paper's actual computation rather than a surrogate.
- The workspace scoring contract now includes both the benefit metric `selfreflect_score` and the constraint metric `summary_length_chars`.
- The environment files now install real dependencies instead of only probing for them.

## Current Status

Current defensible milestone is `core_claim`.

Reason:
- 2026-04-15 update: job `c0be71d5-6eb` completed the paper-aligned official SelfReflect pipeline on Qwen2.5-7B-Instruct and a 50-question Natural Questions subset.
- The reproduced ordering supports the paper's central claim: explicit sampling plus summarization outperformed greedy, while Basic and CoT single-decoding summaries did not.
- The evaluation now reports both the benefit metric `selfreflect_score` and the constraint metric `summary_length_chars`.
- 2026-04-15 update: a read-only implementation audit confirmed the active path is the official-style SelfReflect algorithm in `eval/src/selfreflect`, and `eval/` remains independent of `method/`.
- The remaining writable-cache issue in the official TF-IDF helper has been fixed by routing 20 Newsgroups through `/home/user/data/sklearn_cache`.
- `data/local_datasets.py` has been restored so the Natural Questions local-cache fallback used by `eval/src/selfreflect/generate_answers.py` is available on fresh clones.
- The broad final `data/` ignore rule hid this restored data loader from git; that packaging issue has been fixed.
- The first environment retry failed in `setup.sh` with a scheduler timeout, so `environment/setup.sh` was trimmed to remove redundant explicit `torch` and `numpy` installs.
- The second environment retry hit the same timeout, so the environment strategy is being changed to local wheel installation to avoid network-bound setup.
- `environment/setup.sh` now also pins the Hugging Face and data stack explicitly and avoids `ray[data]` as a loose extra, so setup no longer spends time on resolver backtracking before installation.
- The next blocker was a concrete Python-version mismatch in the scheduler container: `scikit-learn==1.8.0` requires Python 3.11, while setup runs under Python 3.10.12. The pin has been corrected to a Python-3.10-compatible release.
- The offline wheel-cache approach was not practical on the login node because downloading the full PyTorch stack exhausted local workspace storage. The container base has therefore been switched to a PyTorch CUDA runtime image so setup does not need to download the heavy Torch stack at all.
- The latest GPU test job got through environment setup and into the official evaluation entrypoint, then failed on `scipy` import initialization from the scientific stack inherited from the base image. `environment/setup.sh` now force-reinstalls `numpy`, `scipy`, and `scikit-learn` to make the score path deterministic.
- The following retry changed the failure site to `ModuleNotFoundError: No module named 'ray._private'` at the top-level `import ray` in `eval/evaluate.py`. This points to an incomplete Ray installation rather than a method bug, so `environment/setup.sh` now removes any inherited Ray package first and reinstalls the exact pinned `ray==2.46.0` runtime before rerunning the benchmark.
- The latest normal-node retry confirmed the environment fix worked: the job started Ray, loaded Qwen2.5-7B twice for answer generation, completed the answer-generation stage, and entered summary generation before failing in the wrapper on `wandb.log()` because the imported official modules were run without a `wandb.init()` session.
- `eval/evaluate.py` now initializes a single offline Weights & Biases run around the imported official pipeline so the next retry exercises the remaining summary and score stages instead of dying on the wrapper bug.
- The newest retry got past the wrapper bug, finished answer generation, and failed during summary generation because the official helper inferred `gpu_concurrency=4` and Ray/vLLM attempted to place four model workers on the single allocated GPU, exhausting KV-cache memory.
- `eval/src/selfreflect/utils.py` now respects a `SELFREFLECT_MAX_GPU_CONCURRENCY` override, and `scripts/run.sh` exports it as `1` so the next cluster run stays within the scheduler's actual single-GPU allocation.
- The following retry confirmed the concurrency fix: the official pipeline completed answer generation and all summary-generation strategies on Qwen2.5-7B, then moved into the official SelfReflect scoring stage.
- That scoring run failed because `eval/src/selfreflect/calculate_score.py` hardcoded `fetch_20newsgroups(..., data_home='/mnt/tmp')`, but `/mnt/tmp` is read-only inside the compute container. The required 20 Newsgroups archive is already cached under `/home/user/data/sklearn_cache`, so the scorer now reads its cache path from environment with that writable workspace location as the default.

## Latest Measured Results

Paper-aligned run on Natural Questions subset, `Qwen2.5-7B-Instruct`, 50 questions, official SelfReflect pipeline, N=M=10:

| method | selfreflect_score | summary_length_chars |
| --- | ---: | ---: |
| greedy | 88.072 | 111.28 |
| basic | 92.547 | 177.64 |
| cot | 96.211 | 204.78 |
| sample_and_summarize_n10 | 86.021 | 230.96 |

Lower SelfReflect score is better. The key result is that `sample_and_summarize_n10` beats greedy, while Basic and CoT do not.

Legacy reduced run on Natural Questions subset, `Qwen2.5-1.5B-Instruct`, 30 questions:

| method | selfreflect_score |
| --- | ---: |
| greedy | 117.798 |
| basic | 113.369 |
| sample_and_summarize_n10 | 108.451 |

These legacy numbers support the expected ordering, but they come from the reduced pipeline and are retained only as earlier `method_runs` evidence.

## Deviations Still Pending Validation

- Paper setting uses `Qwen2.5-7B-Instruct`; the old run used `Qwen2.5-1.5B-Instruct`.
- Paper uses the released pipeline; the old run used a local approximation.
- Paper uses open-ended QA datasets from Section 5; the packaged minimum reproduction uses the Natural Questions portion only, via a locally cached question file.
- Paper Table 4 uses 1000 questions across multiple datasets; the packaged smoke test uses the 50 locally cached Natural Questions questions to establish the ordering trend before any scale-up.

## Next Step

Retry the stretch GPU job for `sample_and_summarize_n20` on the same 50-question Natural Questions subset, merging its score into the existing `main_comparison` results. This targets `core_claim_plus` by checking the paper's N=20 trend without rerunning the already completed single-decoding baselines.

The first n20 stretch attempt, job `50454ec8-be5`, failed during answer generation before producing scores. vLLM attempted to allocate nearly the full 80 GB GPU for KV cache and then OOMed during initialization. The rerun lowered `SELFREFLECT_GPU_MEMORY_UTILIZATION` to 0.80 and capped `SELFREFLECT_MAX_MODEL_LEN` at 16384 tokens; job `1f29f44e-d3c` confirmed those settings were sufficient to finish answer and summary generation and enter scoring.

Job `5a13d3bf-4c2` then failed earlier on a more memory-constrained assigned GPU while unnecessarily redoing answer generation. The next retry sets `SELFREFLECT_REUSE_OUTPUTS=1`, reuses the existing `data/run_n20/test_answers.json` and `data/run_n20/summaries.json`, and lowers vLLM to `SELFREFLECT_GPU_MEMORY_UTILIZATION=0.55` with `SELFREFLECT_MAX_MODEL_LEN=8192` so the scorer has more memory headroom.

## Latest Failure Diagnosis

- Job `5a13d3bf-4c2` failed in answer generation with `torch.OutOfMemoryError` while initializing the first vLLM actor. The traceback shows only 1.50 GiB free on the 79.18 GiB GPU after vLLM reserved 50.06 GiB, so this was a headroom issue rather than a scoring or method bug.
- The already generated n20 inputs are still available: `data/run_n20/test_answers.json` and `data/run_n20/summaries.json`. Recomputing them is unnecessary for the stretch score.
- `eval/evaluate.py` now honors `SELFREFLECT_REUSE_OUTPUTS=1` and skips answer, summary, or raw-score stages when the corresponding official artifact exists.

## Latest Progress

- The n20 stretch artifacts needed before scoring already exist from job `1f29f44e-d3c`: 50 questions, 20 masked-out answers, 20 conditioning answers, and one `sample_and_summarize` summary per question.
- The latest fix is a wrapper/cache-control patch around stage execution, not a method change. The official masked-token SelfReflect scoring path remains intact.
- The next run should skip the completed generation stages, score the cached n20 summaries, and merge `sample_and_summarize_n20` into `scoring/scores.json` if no further runtime issues appear.
