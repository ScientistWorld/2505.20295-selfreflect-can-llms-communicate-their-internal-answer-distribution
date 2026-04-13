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
