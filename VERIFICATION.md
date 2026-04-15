# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus`. That milestone remains justified: `scoring/scores.json` contains completed Qwen2.5-7B Natural Questions results for the executable `main_comparison`, and `python3 validate.py --compare` passes. The reproduced ordering supports the paper's core claim at reduced scale: the sampled-summary conditions beat greedy, while the single-decoding conditions do not.

## Issues Found

- **Minor:** `scoring/EXPERIMENTS.md` still described a reference-only experiment that is not present in `scoring/scores.json`. The executable experiment documentation should match the scored experiment structure exactly.
- **Minor:** `scripts/setup_gpu.sh` was tracked but unused and referenced local package-cache paths under `/home/user/env_pykgs` and `/home/user/tmp/torch_fix`, which are not portable to a fresh clone.
- **Minor:** `scripts/download.sh` wrote fetched Natural Questions content into a tracked `data/datasets/` path. Public fetched data should be restored under `data/downloads/`, with tracked data used only as the small offline fallback.
- **Cosmetic / infrastructure:** `README.md` is a mounted character-device artifact in this environment and cannot be removed or restored from inside the container (`Device or resource busy`). This affects git cleanliness in the live worker but not the committed benchmark code, scoring, data, scripts, or validation.

## Fixes Applied

- Reduced `scoring/EXPERIMENTS.md` to the one experiment currently present in `scoring/scores.json`: `main_comparison`.
- Removed the unused, nonportable `scripts/setup_gpu.sh` helper.
- Updated `scripts/download.sh` and `data/local_datasets.py` so fetched Natural Questions questions live under `data/downloads/datasets/...`, while the tracked 50-question subset remains a fallback for lightweight offline use.
- Verified download sources:
  - Hugging Face model API for `Qwen/Qwen2.5-7B-Instruct`: HTTP 200.
  - Hugging Face dataset API for `google-research-datasets/natural_questions`: HTTP 200.
  - Scikit-learn 20 Newsgroups source resolves to `https://ndownloader.figshare.com/files/5975967`; `HEAD` to the signed S3 URL returns 403, but a ranged `GET` returns HTTP 206 and one byte as expected.
- Re-ran shell syntax checks, Python compilation for changed data/eval modules, `python3 validate.py --compare`, import-separation checks, and committed-code path scans for `shared/`, `env_pykgs`, and `torch_fix`.

## Final Judgment

The workspace is ready to serve as a research gym for the reproduced target. From-scratch agents can use the method-agnostic problem, evaluation, data loader, and scoring documents without seeing the paper's strategy names in strict method-agnostic docs. Improve-mode agents have the paper method, scripts, and completed reduced-scale results.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: Reduced-scale reproduction on a 50-question Natural Questions subset rather than the full three-dataset, 1000-question-per-dataset paper benchmark.
