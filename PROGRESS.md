# Progress

## What Works

- A reduced SelfReflect pipeline has already run end-to-end on GPU and produced valid `scores.json`.
- The official Apple codebase is now cloned in `method/ml-selfreflect`.
- The official SelfReflect implementation has been vendored into `eval/src/selfreflect` so evaluation no longer depends on `method/`.
- The current implementation audit passed: the active path in `eval/src/selfreflect` follows the paper's actual computation rather than a surrogate.
- The workspace scoring contract now includes both the benefit metric `selfreflect_score` and the constraint metric `summary_length_chars`.
- The environment files now install real dependencies instead of only probing for them.

## Current Status

Current defensible milestone remains `method_runs`.

Reason:
- 2026-04-15 update: a read-only implementation audit confirmed the active path is the official-style SelfReflect algorithm in `eval/src/selfreflect`, and `eval/` remains independent of `method/`.
- The remaining writable-cache issue in the official TF-IDF helper has been fixed by routing 20 Newsgroups through `/home/user/data/sklearn_cache`.
- `data/local_datasets.py` has been restored so the Natural Questions local-cache fallback used by `eval/src/selfreflect/generate_answers.py` is available on fresh clones.
- `python3 validate.py --compare` now passes structurally; the old numerical scores are still stale and will be replaced by the submitted paper-aligned GPU run.
- The older run used a reduced local implementation and a 1.5B model, so it is useful evidence that the pipeline works but not yet the cleanest paper-aligned `core_claim`.
- The prior paper-aligned submission did not leave a completed run artifact or refreshed `scoring/scores.json`.
- The next run is configured to use `Qwen2.5-7B-Instruct` on the cached 50-question Natural Questions subset with the official pipeline and `N=M=10`.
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
- Paper uses open-ended QA datasets from Section 5; the packaged minimum reproduction uses the Natural Questions portion only, via a locally cached question file.
- Paper Table 4 uses 1000 questions across multiple datasets; the packaged smoke test uses the 50 locally cached Natural Questions questions to establish the ordering trend before any scale-up.

## Next Step

Submit a GPU job that:
- verifies `Qwen2.5-7B-Instruct` and the cached Natural Questions question file
- reruns `scripts/run.sh` with the 50-question cached benchmark target after the deterministic Ray reinstall path and writable TF-IDF cache fix
- validates that the wrapper-level offline `wandb.init()` fix lets summary generation and scoring complete
- refreshes `scoring/scores.json`

If `sample_and_summarize_n10 < greedy` and `basic` / `cot` do not beat `greedy`, the workspace can move to `core_claim`.

## Latest Failure Diagnosis

- Job `b7a97150-b3f` ran for about 301 seconds and reached the official summary-generation stage on the paper-aligned Qwen2.5-7B plus Natural Questions smoke benchmark.
- The failure is a real runtime OOM, not an environment import issue: the vendored official utility logged `gpus_per_model=1, gpu_concurrency=4`, then vLLM failed while allocating KV cache with `torch.OutOfMemoryError`.
- This is consistent with Ray over-parallelizing the workload inside a one-GPU job allocation. The next retry caps GPU concurrency to one worker so the official pipeline can finish instead of oversubscribing memory.

## Latest Progress

- Job `910339db-d87` advanced materially beyond the previous run: it completed official answer generation, completed official summary generation for `greedy`, `basic`, `cot`, and `sample_and_summarize`, saved the generated summaries, and entered `calculate_score.py`.
- The new blocker is not methodological. It is a cache-path bug in the vendored official scorer, which tries to place the scikit-learn 20 Newsgroups cache under `/mnt/tmp` even though that mount is read-only in the job environment.
- The workspace already contains the required archive at `/home/user/data/sklearn_cache/20news-bydate_py3.pkz`, so the next run should stay fully offline and proceed into actual score calculation.
