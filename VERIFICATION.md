# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus`. That milestone is justified: `scoring/scores.json` contains completed Qwen2.5-7B Natural Questions results for the executable `main_comparison`, and `python3 validate.py --compare` passes. The reproduced ordering supports the paper's core claim at reduced scale: the sampled-summary condition beats greedy, while the single-decoding conditions do not.

## Issues Found

- **Minor:** `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, and the high-level scoring guidance files leaked specific method names into from-scratch-facing documentation.
- **Minor:** Tracked root logs `app.log` and `debug.log` were unused runtime artifacts in the workspace root.
- **Cosmetic / infrastructure:** `README.md`, `manifest.json`, and `protocol.md` are mounted character-device artifacts in this environment and cannot be removed or restored from inside the container (`Device or resource busy`). This affects git cleanliness but not the packaged benchmark code, scoring, data, scripts, or validation.

## Fixes Applied

- Rewrote `briefing/evaluation.md` to describe the evaluation protocol and output contract without naming the paper's summary-generation strategies.
- Rewrote `scoring/EXPERIMENTS.md` to describe experiments at a high level without method leakage.
- Refined `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md` so they preserve the benchmark constraints without revealing the paper's named strategies.
- Removed tracked root runtime logs `app.log` and `debug.log`.
- Verified download sources:
  - Hugging Face model API for `Qwen/Qwen2.5-7B-Instruct`: HTTP 200.
  - Hugging Face dataset API for `google-research-datasets/natural_questions`: HTTP 200.
  - Scikit-learn 20 Newsgroups source resolves to the expected Figshare artifact; `HEAD` to the signed S3 URL returns 403, but a ranged `GET` returns HTTP 206 and one byte as expected.

## Final Judgment

The workspace is ready to serve as a research gym for the reproduced target. From-scratch agents can use the method-agnostic problem, evaluation, data loader, and scoring documents without seeing the paper's strategy names in the strict method-agnostic docs. Improve-mode agents have the paper method, scripts, and completed reduced-scale results.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: Reduced-scale reproduction on a 50-question Natural Questions subset rather than the full three-dataset, 1000-question-per-dataset paper benchmark.
