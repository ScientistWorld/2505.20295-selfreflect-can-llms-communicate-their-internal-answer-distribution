# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-15 01:42] - method_runs
- Confirmed the active evaluation path vendors the official SelfReflect algorithm: masked-token judge prompts compare summary context against sampled-answer context with tau=5 logit flattening and Wasserstein-style distance.
- Fixed the remaining scorer cache path so the 20 Newsgroups TF-IDF stopword helper uses the writable offline workspace cache instead of `/mnt/tmp`.
- Restored `data/local_datasets.py` so the Natural Questions offline fallback used by `eval/` exists on fresh clones.
- Validation now passes structurally; the next submitted GPU job will refresh `scoring/scores.json` with the paper-aligned Qwen2.5-7B Natural Questions run.
