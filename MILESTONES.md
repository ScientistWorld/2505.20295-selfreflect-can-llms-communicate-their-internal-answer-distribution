# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-04-05 10:54] - none
- **Audit completed** — implementation is verified as real (not surrogate)
- SelfReflect metric in `eval/selfreflect_metric.py` correctly implements paper's algorithm:
  - Masked-token prediction with judge LLM using vLLM LogitsProcessor
  - 1-Wasserstein distance (0.5 * L1 between softmaxed logits)
  - Temperature τ=5 for logit flattening
  - TF-IDF stopword filtering from 20 Newsgroups corpus
- All summary strategies implemented: greedy, basic, cot, sample_and_summarize
- Evaluation pipeline is independent (no imports from method/)
- `scoring/reference.json` validates correctly
- Container build failed (Docker Hub rate limits)

### [2026-04-09] - method_runs (in progress)
- Fixed `container.def` — removed pip installs from `%post` section (should only be in `setup.sh`)
- Fixed base image to use `nvcr.io/nvidia/cuda:12.1.0-runtime-ubuntu22.04`
- Container build now clean (no duplicate pip installs)
- Submitting GPU job to verify SelfReflect pipeline runs end-to-end
