# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-13 00:00] - method_runs
- Verified the workspace already had an end-to-end reduced SelfReflect run producing scores.
- Audited the local implementation against the paper and the released Apple repository.
- Cloned the official repository into `method/ml-selfreflect`.
- Vendored the official SelfReflect pipeline into `eval/src/selfreflect` to keep evaluation independent from `method/`.
- Reworked scripts, environment files, and scoring metadata for a paper-aligned Natural Questions plus Qwen2.5-7B run.
- Prepared the next submission to test the minimum paper-aligned `core_claim`.

### [2026-04-13 11:20] - method_runs
- Re-audited the packaged benchmark after milestone reset and confirmed the active implementation is the real SelfReflect algorithm, not a surrogate.
- Tightened all default scripts to the actually cached 50-question Natural Questions subset so the next run does not overclaim coverage.
- Confirmed that `scoring/scores.json` is still stale legacy evidence and must be refreshed by a new paper-aligned GPU run before `core_claim` can be restored.

### [2026-04-13 11:40] - method_runs
- The paper-aligned resubmission was blocked by a `setup.sh` timeout rather than a method or script failure.
- Reduced environment setup work by removing redundant explicit `torch` and `numpy` installs, leaving `vllm` to pull its compatible runtime dependencies.
- Prepared the same paper-aligned smoke run for resubmission with the lighter environment.

### [2026-04-13 11:55] - method_runs
- A second setup attempt timed out as well, indicating that online dependency installation is the actual bottleneck.
- Switched `environment/setup.sh` to prefer an offline local wheel cache under `environment/wheels/` when present.
- Started pre-downloading the required Python wheels into the workspace so the next submission can avoid setup-time network stalls.

### [2026-04-13 12:10] - method_runs
- Tightened `environment/setup.sh` further by pinning the Hugging Face stack and replacing `ray[data]` with explicit `ray`, `pandas`, and `pyarrow` requirements.
- This change removes the resolver backtracking seen during local wheel-cache preparation and keeps the runtime dependencies aligned with the SelfReflect pipeline.
- Prepared another environment retry using the same paper-aligned smoke-run payload.

### [2026-04-13 12:20] - method_runs
- The next environment failure exposed a specific incompatibility instead of a generic timeout: `scikit-learn==1.8.0` is not installable on the scheduler's Python 3.10.12 image.
- Corrected the `scikit-learn` pin in `environment/setup.sh` to a Python-3.10-compatible release while keeping the rest of the runtime stack fixed.
- Prepared another resubmission of the same paper-aligned smoke run after this compatibility fix.

### [2026-04-13 12:35] - method_runs
- The next bottleneck was still setup-time package volume rather than a new compatibility issue.
- Switched `environment/container.def` from a bare CUDA runtime image to a PyTorch CUDA runtime image so the heavy Torch/CUDA stack is present before `setup.sh` runs.
- Kept the pinned Python-layer dependencies in `setup.sh` and prepared another retry of the same paper-aligned smoke run.

### [2026-04-13 14:40] - method_runs
- The rebuilt environment finally launched the paper-aligned job and reached `eval/evaluate.py`, which confirms the packaged SelfReflect pipeline still executes end-to-end up to scoring on the cluster.
- The run then failed inside `scikit-learn` because the container was using a broken inherited `scipy` installation rather than a clean pinned scientific stack.
- Forced `numpy`, `scipy`, and `scikit-learn` reinstalls in `environment/setup.sh` so the next submission can evaluate the official score computation instead of dying during import.

### [2026-04-13 15:00] - method_runs
- The next cluster retry moved the failure point again: the job now imports past the scientific stack and fails immediately on `import ray`.
- This indicates the current environment is inheriting a broken Ray install from the base image rather than the pinned runtime dependency.
- Updated `environment/setup.sh` to uninstall any inherited Ray package first and then reinstall the exact pinned `ray==2.46.0` runtime so the next job tests the official pipeline instead of the broken import path.

### [2026-04-13 18:25] - method_runs
- The first normal-node retry after the Ray fix made it through environment setup, launched the official answer-generation stage, and entered summary generation on Qwen2.5-7B with the cached 50-question Natural Questions benchmark.
- The new failure is in the local wrapper rather than the paper code or environment: `eval/evaluate.py` imported the official modules directly, but `generate_summaries.py` expects an active `wandb.init()` before calling `wandb.log()`.
- Patched `eval/evaluate.py` to create one offline Weights & Biases run around the imported official pipeline so the next submission can continue into full summary generation and score computation.

### [2026-04-13 18:40] - method_runs
- The next retry confirmed the wrapper fix and moved the failure deeper into the official pipeline: answer generation completed and summary generation started on the paper-aligned Qwen2.5-7B benchmark.
- The job then failed with a true vLLM CUDA OOM because the vendored official GPU planner inferred `gpu_concurrency=4` and Ray attempted to launch four workers inside a single-GPU allocation.
- Patched `eval/src/selfreflect/utils.py` to honor an explicit `SELFREFLECT_MAX_GPU_CONCURRENCY` cap and set that cap in `scripts/run.sh` so the next submission tests full completion instead of GPU oversubscription.

### [2026-04-13 19:05] - method_runs
- The next retry validated the GPU-concurrency patch: the official Qwen2.5-7B pipeline completed answer generation and all summary-generation strategies on the cached 50-question Natural Questions benchmark.
- The run then entered the official SelfReflect scoring stage and failed on a filesystem bug rather than a model or environment issue: `calculate_score.py` hardcoded the scikit-learn 20 Newsgroups cache to `/mnt/tmp`, which is read-only inside the compute container.
- Patched the scorer to read its cache directory from environment and default to `/home/user/data/sklearn_cache`, which already contains the required `20news-bydate_py3.pkz` archive for offline execution on compute nodes.
