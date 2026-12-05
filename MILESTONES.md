# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-04-15 01:42] - method_runs
- Confirmed the active evaluation path vendors the official SelfReflect algorithm: masked-token judge prompts compare summary context against sampled-answer context with tau=5 logit flattening and Wasserstein-style distance.
- Fixed the remaining scorer cache path so the 20 Newsgroups TF-IDF stopword helper uses the writable offline workspace cache instead of `/mnt/tmp`.
- Restored `data/local_datasets.py` so the Natural Questions offline fallback used by `eval/` exists on fresh clones.
- Validation now passes structurally; the next submitted GPU job will refresh `scoring/scores.json` with the paper-aligned Qwen2.5-7B Natural Questions run.

### [2026-04-15 02:18] - core_claim
- Job `c0be71d5-6eb` completed the official SelfReflect answer generation, summary generation, and scoring stages for Qwen2.5-7B-Instruct on the 50-question Natural Questions subset.
- Reproduced the core ordering: `sample_and_summarize_n10` scored 86.021, below greedy at 88.072, while basic and CoT remained worse than greedy at 92.547 and 96.211.
- The run also measured the constraint metric `summary_length_chars` for all scored methods.
- The job exit code was caused by a packaging validator error after score writing; the broad `data/` ignore rule has been removed so the local dataset loader and small Natural Questions cache can be tracked.

### [2026-04-15 02:25] - core_claim
- Stretch job `50454ec8-be5` attempted `sample_and_summarize_n20` but failed during vLLM initialization with a CUDA OOM before writing n20 scores.
- Added configurable vLLM GPU memory utilization and max model length controls, and lowered the stretch job defaults to reduce KV-cache pressure while preserving the SelfReflect computation.

### [2026-04-15 03:05] - core_claim
- Stretch job `1f29f44e-d3c` confirmed the lower-memory settings work: the official pipeline completed n20 answer generation, completed n20 summary generation, saved `data/run_n20/summaries.json`, and entered SelfReflect scoring.
- The job failed while initializing the scoring LLM because `gpu_memory_utilization` was passed both through shared vLLM kwargs and as the scorer's explicit argument.
- Fixed the duplicate vLLM keyword path while keeping the official SelfReflect scoring computation unchanged.

### [2026-04-15 03:24] - core_claim
- Retry job `5a13d3bf-4c2` used the scorer fix but landed on a GPU with insufficient free memory and OOMed while redoing answer generation before any n20 score was written.
- Added a cache-aware evaluation path so the next stretch retry reuses the already generated n20 answers and summaries and proceeds directly to official SelfReflect scoring.
- Lowered the stretch job's vLLM memory fraction and max sequence length to leave headroom on crowded nodes without changing the SelfReflect algorithm.

### [2026-04-15 03:35] - core_claim_plus
- Job `90bdeaed-73c` reused the cached N=20 answer and summary artifacts, completed the official SelfReflect masked-token scoring stage, and passed `python3 validate.py --compare`.
- Added `sample_and_summarize_n20` to the same 50-question Natural Questions comparison: 85.999 SelfReflect score with 245.12 average summary characters.
- The scaled reproduction now covers greedy, basic, CoT, sample-and-summarize N=10, and sample-and-summarize N=20 for Qwen2.5-7B-Instruct, preserving the paper's core ordering.

### [2026-04-15 04:10] - core_claim_plus
- Continuation audit confirmed the active evaluator implements the paper's SelfReflect masked-token scoring path in `eval/src/selfreflect` and that the existing `scores.json` values are from completed jobs rather than hardcoded paper numbers.
- Fixed the audit findings: default model/Hugging Face/scikit-learn caches now live under `data/downloads/`, `scripts/download.sh` repopulates those resources on a fresh clone, and the stale duplicate `eval/selfreflect_metric.py` scorer was replaced by a compatibility shim.
- Re-ran lightweight checks: shell syntax, Python compilation for changed modules, and `python3 validate.py --compare` all pass.

### [2026-04-15 04:20] - core_claim_plus
- Final audit re-ran `python3 validate.py --compare`; scoring, import separation, gitignored-import checks, and shared-path checks all passed.
- Confirmed `scoring/scores.json` still contains the completed Qwen2.5-7B Natural Questions results for greedy, basic, CoT, sample-and-summarize N=10, and sample-and-summarize N=20.
- No additional GPU job is needed: the reduced official SelfReflect benchmark already supports the core paper claim plus the N=20 stretch setting.

### [2026-04-15 04:25] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Tightened method-agnostic evaluation, experiment, target, constraint, and direction documentation so from-scratch agents are not given the paper's summary-generation strategy names in problem-facing docs.
- Re-ran `python3 validate.py --compare`; all checks passed.

### [2026-04-15 04:30] - core_claim_plus
- Sub-agent audit confirmed the active evaluator remains method-independent and the scored results come from completed runs.
- Fixed the standalone greedy baseline wrapper so it writes into `main_comparison` and merges with existing scores instead of creating an orphan `greedy_baseline` experiment.
- Re-ran shell syntax checks and `python3 validate.py --compare`; all checks passed.

### [2026-04-15 04:35] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Removed an unused nonportable GPU setup helper, aligned `scoring/EXPERIMENTS.md` with the single executable scored experiment, and moved fetched Natural Questions restore paths under `data/downloads/` while keeping the tracked subset as a fallback.
- Verified Hugging Face and 20 Newsgroups download sources, re-ran shell syntax checks, Python compilation, path scans, and `python3 validate.py --compare`; all checks passed.

### [2026-04-16 00:00] - core_claim_plus
- Sub-agent and local audits confirmed the implemented algorithm is the paper's actual SelfReflect procedure: sampled answer contexts and candidate summaries are compared through masked-token judge distributions with tau=5 flattening and Wasserstein-style distance.
- Re-ran shell syntax checks, Python compilation, path scans, and `python3 validate.py --compare`; all checks passed, and `eval/` remains independent of `method/`.
- Fixed the `scripts/download.sh` 20 Newsgroups idempotency check to match sklearn's actual cached file so fresh-clone setup does not unnecessarily refetch that resource.

### [2026-04-16 01:49] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Verified current download sources for the Hugging Face model, Natural Questions dataset metadata, and 20 Newsgroups archive.
- Documented the reusable precomputed-summary evaluation interface for future methods, then re-ran lightweight validation checks.

### [2026-04-24 14:55] - core_claim_plus
- Final packaging and integrity audit preserved `core_claim_plus`; no new GPU run was needed because the reproduced scores were unchanged.
- Fixed the remaining fresh-clone entrypoint issue by exporting the packaged `.python_packages` and `eval` paths from all public scripts, not only the split-run harness.
- Tightened benchmark integrity without changing recorded numbers: the default judge is now fixed to the packaged Qwen2.5-7B-Instruct path, scoring now fails on missing summaries instead of silently skipping questions, and the reference/evaluation docs now explicitly mark the paper-vs-packaged comparison as directional.

### [2026-04-24 15:00] - core_claim_plus
- Added a reduced Section 4.1 metric-validation pipeline in `eval/` that reuses the cached Natural Questions answer-distribution artifacts from the completed main run.
- The new path prepares deterministic good, truncated almost-good, and mismatched bad summaries, then scores them with the same vendored official SelfReflect scorer used by the main experiment.
- Updated `scripts/run.sh` for a score-only GPU submission so the next job tests the secondary metric-discrimination claim without redoing answer generation.

### [2026-04-24 15:10] - core_claim_plus
- Final verification preserved `core_claim_plus`.
- Removed method-specific wording from the gym-facing scoring docs so `scoring/EXPERIMENTS.md` and `scoring/TARGETS.md` stay compatible with from-scratch scientist agents.
- Re-checked validation, portability, and download-source integrity, then replaced the pending score-only submission with a final closeout because no extra compute was needed.

### [2026-12-05] - core_claim_plus (iteration 11, hardening)
- Rebuilt train and hidden-test evaluators: 150 train / 300 held-out test questions over NQ-open, TriviaQA and SimpleQA; N = 50 reference samples as in the paper; methods run by the evaluator through a budgeted model API; worst values on any failure; sha256-checked judge.
- Hidden test: Sample & Summarize N=10 92.23, N=20 91.33 < greedy 96.89 < basic 100.51 < CoT 102.14 (paper: 91, 90, 96, 99, 101).
- Primary metric is now SelfReflect + 0.03 x characters so pasting raw samples does not pay; details in HARDENING.md.
