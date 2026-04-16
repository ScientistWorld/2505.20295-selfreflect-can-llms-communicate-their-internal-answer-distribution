# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus`. That milestone remains justified: `scoring/scores.json` contains completed Qwen2.5-7B Natural Questions results for the executable `main_comparison`, and the reproduced ordering supports the paper's core claim at reduced scale. The scored sample-based summary conditions beat greedy, while the single-decoding conditions do not.

## Issues Found

- **Minor:** `briefing/evaluation.md` did not explicitly document the precomputed-summary interface that future methods should use to run the scorer without relying on bundled summary generators.
- **Minor:** A sub-agent flagged that `reference.json` includes the paper's reference-only metric-validation experiment while `scores.json` includes only `main_comparison`. This is acceptable because `TARGETS.md` and `EXPERIMENTS.md` name only the executable scored target, but the distinction should be understood as context rather than a missing run.
- **Cosmetic / infrastructure:** The live worker still has unrelated mounted/system changes in files such as `README.md`, `jobs/`, `manifest.json`, and `trajectory/`. These are outside the benchmark source files verified here.

## Fixes Applied

- Added a reusable precomputed-summary section to `briefing/evaluation.md`.
- Added the same interface hint to `scripts/evaluate.sh` so future agents can discover it from the command entry point.
- Verified download sources:
  - Hugging Face model config for `Qwen/Qwen2.5-7B-Instruct`: HTTP 200 after redirect.
  - Hugging Face dataset API for `google-research-datasets/natural_questions`: HTTP 200.
  - Scikit-learn 20 Newsgroups source `https://ndownloader.figshare.com/files/5975967`: ranged `GET` resolves to the signed S3 object and returns HTTP 206.
- Re-ran shell syntax checks, Python compilation for evaluation/data modules, path scans for nonportable `shared/` references, and `python3 validate.py --compare`.

## Final Judgment

The workspace is ready to serve as a research gym for the reproduced target. From-scratch agents can use the method-agnostic problem, evaluation, data loader, and scoring documents without seeing the paper's strategy names in strict method-agnostic docs. Improve-mode agents have the paper method, scripts, and completed reduced-scale results.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: Reduced-scale reproduction on a 50-question Natural Questions subset rather than the full three-dataset, 1000-question-per-dataset paper benchmark.
