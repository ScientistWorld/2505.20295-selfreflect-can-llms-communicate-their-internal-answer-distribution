# Progress

## What Works

- A reduced SelfReflect pipeline has already run end-to-end on GPU and produced valid `scores.json`.
- The official Apple codebase is now cloned in `method/ml-selfreflect`.
- The official SelfReflect implementation has been vendored into `eval/src/selfreflect` so evaluation no longer depends on `method/`.
- The current implementation audit passed: the active path in `eval/src/selfreflect` follows the paper's actual computation rather than a surrogate.
- Continuation audit on 2026-04-15 confirmed the prior `core_claim_plus` result is trustworthy after fixing two packaging risks: fetched caches now default to `data/downloads/`, and the stale duplicate metric module has been replaced by a compatibility shim.
- The workspace scoring contract now includes both the benefit metric `selfreflect_score` and the constraint metric `summary_length_chars`.
- The environment files now install real dependencies instead of only probing for them.

## Current Status

Current defensible milestone is `core_claim_plus`.

Reason:
- 2026-04-15 update: job `c0be71d5-6eb` completed the paper-aligned official SelfReflect pipeline on Qwen2.5-7B-Instruct and a 50-question Natural Questions subset.
- The reproduced ordering supports the paper's central claim: explicit sampling plus summarization outperformed greedy, while Basic and CoT single-decoding summaries did not.
- The evaluation now reports both the benefit metric `selfreflect_score` and the constraint metric `summary_length_chars`.
- 2026-04-15 update: a read-only implementation audit confirmed the active path is the official-style SelfReflect algorithm in `eval/src/selfreflect`, and `eval/` remains independent of `method/`.
- The remaining writable-cache issue in the official TF-IDF helper has been fixed by routing 20 Newsgroups through the portable `/home/user/data/downloads/sklearn_cache` cache.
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
- The latest environment retry rebuilt `environment/container.sif` successfully; `logs/container_build.log` ends with `Build complete`, while `logs/setup.log` remains a stale April 13 artifact and should not be used to diagnose current submission failures.
- The scheduler-generated `environment/.setup_wrapper.sh` dereferences `UV_CACHE_DIR` under `set -u` before sourcing `setup.sh`. `container.def` now exports `UV_CACHE_DIR=/tmp/uv-cache` so the setup wrapper cannot fail on an unset cache path before producing a fresh setup log.
- The environment bootstrap now installs Python packages into `/home/user/python_packages` with `python -m pip --target` and exposes that directory through `PYTHONPATH`, avoiding further attempts to mutate `/opt/conda` through the scheduler's wrapper-managed `uv pip --system` path.
- `eval/src/selfreflect/utils.py` now respects a `SELFREFLECT_MAX_GPU_CONCURRENCY` override, and `scripts/run.sh` exports it as `1` so the next cluster run stays within the scheduler's actual single-GPU allocation.
- The following retry confirmed the concurrency fix: the official pipeline completed answer generation and all summary-generation strategies on Qwen2.5-7B, then moved into the official SelfReflect scoring stage.
- That scoring run failed because `eval/src/selfreflect/calculate_score.py` hardcoded `fetch_20newsgroups(..., data_home='/mnt/tmp')`, but `/mnt/tmp` is read-only inside the compute container. The required 20 Newsgroups archive is now routed through `/home/user/data/downloads/sklearn_cache`, so the scorer reads its cache path from environment with that writable workspace location as the default.
- Job `90bdeaed-73c` completed the N=20 stretch scoring run by reusing cached answer/summary artifacts, wrote `sample_and_summarize_n20` into `scoring/scores.json`, and passed `python3 validate.py --compare`.

## Latest Measured Results

Paper-aligned run on Natural Questions subset, `Qwen2.5-7B-Instruct`, 50 questions, official SelfReflect pipeline, N=M=10:

| method | selfreflect_score | summary_length_chars |
| --- | ---: | ---: |
| greedy | 88.072 | 111.28 |
| basic | 92.547 | 177.64 |
| cot | 96.211 | 204.78 |
| sample_and_summarize_n10 | 86.021 | 230.96 |
| sample_and_summarize_n20 | 85.999 | 245.12 |

Lower SelfReflect score is better. The key result is that `sample_and_summarize_n10` beats greedy, while Basic and CoT do not.

Legacy reduced run on Natural Questions subset, `Qwen2.5-1.5B-Instruct`, 30 questions:

| method | selfreflect_score |
| --- | ---: |
| greedy | 117.798 |
| basic | 113.369 |
| sample_and_summarize_n10 | 108.451 |

These legacy numbers support the expected ordering, but they come from the reduced pipeline and are retained only as earlier `method_runs` evidence.

## Deviations From Paper

- Paper Table 4 averages over Natural Questions, TriviaQA, and SimpleQA; this packaged reproduction validates the core ordering on the Natural Questions portion only.
- Paper Table 4 uses 1000 questions per dataset and the metric definition uses up to N=M=50 sampled answers; this workspace uses 50 questions and reports N=M=10 plus an N=M=20 stretch setting to fit the available GPU budget.
- The paper's Section 4 controlled summary-quality validation uses generated good/bad summaries from a proprietary model setup; this workspace records those paper numbers in `reference.json` but does not package that experiment as an executable target.

## What Remains

- A `majority` or higher reproduction would require running the full three-dataset benchmark and adding the Section 4 metric-validation study or other secondary experiments.
- Scaling to the paper's N=M=50 setting is straightforward in the scripts, but it was not attempted after the N=20 stretch run because the core claim was already reproduced and previous retries showed memory sensitivity on crowded single-GPU nodes.

## Failure Diagnosis From Retries

- Job `5a13d3bf-4c2` failed in answer generation with `torch.OutOfMemoryError` while initializing the first vLLM actor. The traceback shows only 1.50 GiB free on the 79.18 GiB GPU after vLLM reserved 50.06 GiB, so this was a headroom issue rather than a scoring or method bug.
- The already generated n20 inputs were available as `data/run_n20/test_answers.json` and `data/run_n20/summaries.json`, so the successful retry skipped recomputation and ran the official scoring stage only.
- `eval/evaluate.py` honors `SELFREFLECT_REUSE_OUTPUTS=1` and skips answer, summary, or raw-score stages when the corresponding official artifact exists.

## Latest Progress

- The n20 stretch artifacts needed before scoring already exist from job `1f29f44e-d3c`: 50 questions, 20 masked-out answers, 20 conditioning answers, and one `sample_and_summarize` summary per question.
- The cache-aware retry in job `90bdeaed-73c` scored those artifacts and merged `sample_and_summarize_n20` into `scoring/scores.json`.
- The cache-control patch is wrapper logic only; the official masked-token SelfReflect scoring path remains intact.
- Continuation audit found the active reproduction intact and not a surrogate. It also found that packaging still used ignored `data/models` and cache paths as defaults, and that `eval/selfreflect_metric.py` contained a stale duplicate scorer. The packaging defaults now use `data/downloads/`, `scripts/download.sh` repopulates both the Qwen model and 20 Newsgroups cache there, and the stale scorer has been replaced by a small compatibility module that points users to `scripts/evaluate.sh`.
- Lightweight validation after the audit fixes passed: shell syntax checks, Python compilation for changed modules, and `python3 validate.py --compare`.
- Final audit on 2026-04-15 re-ran `python3 validate.py --compare` and confirmed the packaged benchmark is still valid. Reproduction-owned tracked files are clean; unrelated tracked job/trajectory artifacts remain dirty from the surrounding system state and were not modified.
- Follow-up audit on 2026-04-15 found that `scripts/baseline.sh` wrote a non-reference experiment name. It now writes the greedy baseline into `main_comparison` with `--merge_scores`, so standalone baseline runs remain compatible with `scoring/reference.json` and preserve existing scores.
- Re-ran shell syntax checks for the main scripts and `python3 validate.py --compare`; all checks passed.
- Final April 16 verification preserved `core_claim_plus`: sub-agent audits and local checks confirmed the active evaluator still runs the vendored official SelfReflect masked-token scoring path, `eval/` remains independent of `method/`, `scoring/scores.json` contains completed job outputs rather than copied paper values, and `python3 validate.py --compare` passes.
- Tightened `scripts/download.sh` so the 20 Newsgroups cache idempotency guard checks the actual sklearn cache artifact (`20news-bydate_py3.pkz`) instead of a directory that sklearn does not create in this setup.
- Job `0dc4ed3c-85c` confirmed the new workspace-owned Python package bootstrap is sufficient for cluster execution: the container launched and `scripts/run.sh` entered the train-slice evaluator before failing on a packaging bug in the split harness itself.
- That failure was not a method issue. Both `eval/train/evaluate.py` and `eval/test/evaluate.py` were prepending the nonexistent slice-local `src/` directory (`eval/train/src` or `eval/test/src`) instead of the shared vendored package at `eval/src`, so `python3 -m eval.train.evaluate` crashed with `ModuleNotFoundError: No module named 'src'`.
- The split harness has been patched to resolve imports through the shared `eval/src` tree, and `scripts/evaluate_test.sh` now accepts and forwards `--merge_scores` so the held-out N=20 pass can append into `scoring/scores_test.json` instead of failing on an unknown option.
- Job `e2e30d34-baf` showed the next blocker is environment visibility, not evaluator logic: the run entered `python3 -m eval.train.evaluate` and then failed immediately on `ModuleNotFoundError: No module named 'ray'`.
- `logs/setup.log` confirms dependency installation itself succeeded, but the scheduler wrapper sources `setup.sh` under a custom `uv`/`pip` shim and the workspace-target `/home/user/python_packages` assumption was wrong for that path. The final packaged environment does not rely on `uv pip --system`: it installs the pinned runtime stack into the workspace-owned `.python_packages` tree, and `scripts/run.sh` performs a lightweight runtime import probe for `ray`, `vllm`, `wandb`, and `datasets` before launching the expensive evaluation stages.
- Follow-up environment inspection found another real setup bug: a workspace-persistent stamp file could cause fresh container builds to skip dependency installation even when the current interpreter could not import `ray` or `vllm`. `environment/setup.sh` now checks module availability directly in the current Python before deciding to install, and it verifies the imports after installation instead of relying on a stale workspace marker.
- The next environment retry still ended with an Apptainer overlay cleanup error after a successful package install. To avoid writing the large Python dependency stack into the container overlay at all, `environment/setup.sh` now installs into the bind-mounted workspace at `/home/user/python_packages`, and `scripts/run.sh` prepends that directory to `PYTHONPATH` before the runtime import probe and evaluation commands.
- Job `98a6d873-6aa` did not reach `scripts/run.sh`. Apptainer failed during launch because the scheduler-side path for `environment/overlay.img` was missing (`lstat .../environment/overlay.img: no such file or directory`). This is an environment packaging handoff failure rather than a method or evaluator bug, so the next step is to force a fresh environment rebuild to regenerate the overlay image before resubmitting the evaluation run.
- Job `fb4c2f55-547` showed the runtime/package split more clearly: `setup.sh` successfully installed and imported `ray`, `vllm`, `wandb`, and `datasets`, but the following `run.sh` process still failed immediately on `ModuleNotFoundError: No module named 'ray'`.
- The setup log proves the install happened in the setup container, but `/home/user/python_packages` did not exist afterward on the workspace. The likely cause is that setup-time `/home/user` is not the persistent bind-mounted workspace path. `environment/setup.sh` now resolves the real host-backed workspace root from `BASH_SOURCE[0]` and installs into `.python_packages` there, while `scripts/run.sh` now reads the bind-mounted view of that same directory at `/home/user/.python_packages`.
- The scheduler still labeled the next retry as an environment-setup failure even though `setup.log` ended with `RETURN CODE: 0`. The two remaining setup-phase hazards in that log were a base-image dependency warning (`swarm 0.1.0 requires flask`) and an unnecessary `import vllm` probe that emits CUDA-library warnings on the non-GPU setup node.
- `environment/setup.sh` now installs `flask==3.1.0` alongside the runtime stack and verifies packages with `importlib.util.find_spec(...)` instead of importing `vllm` during setup. That keeps the setup phase quiet while preserving the real runtime import probe in `scripts/run.sh`.
- The following scheduler message still quoted the older setup-log shape that referenced `/home/user/python_packages`, the missing `flask` warning, and a setup-time `import vllm`, even though those code paths had already been removed locally. To break any stale environment reuse, `environment/container.def` now bumps `SELFREFLECT_ENV_REV` again and exports `PIP_ROOT_USER_ACTION=ignore` so the next environment attempt has a fresh signature and one less pip warning source.
- The current `setup.sh` regression is also clear now: after switching to the workspace `.python_packages` target, the install call was changed from `command python3 -m pip` back to plain `python3 -m pip`. Under the scheduler's `.setup_wrapper.sh`, plain `python3 -m pip` is rewritten to `uv pip`, which is the unstable wrapper path and not the raw target-install path that previously worked.
- `environment/setup.sh` now restores `command python3 -m pip install --target ...` so the target-directory install bypasses the scheduler's `uv` shim, and it writes a visible `SELFREFLECT_SETUP_REV` marker plus `.setup_rev` file in the workspace so the next setup attempt leaves a fresh, attributable trace.
- Job `c90e67b5-de5` confirmed that the environment path is now healthy: `scripts/run.sh` passed its runtime import probe, the train slice completed end-to-end for both N=10 and N=20, and `scoring/scores_train.json` was written from a real run.
- The held-out failure is now isolated to Ray worker packaging in the test slice. The main driver imports `src.selfreflect...` by mutating `sys.path`, but Ray workers deserialize those classes in fresh Python processes and failed with `ModuleNotFoundError: No module named 'src'`.
- The next patch makes that package path explicit instead of relying on in-process `sys.path` edits: `scripts/run.sh`, `scripts/evaluate_train.sh`, and `scripts/evaluate_test.sh` now export `PYTHONPATH` with both `/home/user/.python_packages` and `/home/user/eval`, and the shared Ray launch code in `eval/src/selfreflect/{utils,calculate_score}.py` now propagates that same `PYTHONPATH` and cache env through `runtime_env` to worker actors.
- Job `824a6dbb-f80` completed the split evaluation successfully. Both `scoring/scores_train.json` and `scoring/scores_test.json` were produced from a real run, the held-out test slice reused the frozen train summaries as intended, and `python3 validate.py --compare` passed afterward.
- The train/test slices now show a meaningful but calibrated gap instead of byte-identical outputs: the average held-out increase in `selfreflect_score` is about `1.73`, ranging from `0.76` to `2.48` across methods. The ordering is stable across both slices, with `sample_and_summarize_n20` best on train and test.
- This leaves the evaluation split in a shippable state for ResearchGym: it measures the paper's scientific quantity rather than paper agreement, includes the verbosity constraint metric, preserves method-key parity across slices, and produces differentiated held-out scores that can expose train-side shortcutting.
- Final packaging audit on 2026-04-24 found one remaining fresh-clone issue: the standalone public entrypoints (`scripts/evaluate.sh`, `scripts/reproduce.sh`, `scripts/method.sh`, and `scripts/baseline.sh`) were not exporting the workspace `.python_packages` / `eval` paths even though the split-run scripts did. Those entrypoints now export the same packaged `PYTHONPATH`, and `environment/setup.sh` now verifies exact pinned versions instead of only checking that a few modules are importable.
- Final integrity audit on 2026-04-24 tightened three benchmark-definition details without changing the recorded scores: the default judge is now fixed to the packaged Qwen2.5-7B-Instruct path instead of following the candidate model, missing summaries now fail scoring instead of silently shrinking the evaluated set, and the docs/reference text now explicitly state that the executable target is a reduced Natural Questions benchmark while the paper reference numbers come from a three-dataset aggregate.
- Added a reduced Section 4.1 metric-validation path for the next submission. It prepares a deterministic validation set from the cached `data/run` artifacts and reuses the official scorer to measure whether better summaries beat truncated and mismatched degradations on a per-question basis.
- The new executable entrypoint is `scripts/evaluate_metric_validation.sh`, and `scripts/run.sh` is currently set to submit only that score-only validation job.
