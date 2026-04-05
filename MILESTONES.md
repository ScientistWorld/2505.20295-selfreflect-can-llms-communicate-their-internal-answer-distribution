# Reproduction Milestones

**Current: method_runs** (in progress)

## Progress Log

### [2026-04-04] - none
- Read and analyzed the paper: SelfReflect (Kirchhof et al., 2025)
- Paper proposes a metric to measure how faithfully an LLM's text summary represents its internal answer distribution
- Core finding: LLMs cannot self-reflect on their uncertainty without explicit sampling
- Sample & Summarize (sampling multiple answers and feeding back) achieves faithful summaries

### [2026-04-04] - method_runs (in progress)
- Implemented SelfReflect metric in `eval/selfreflect_metric.py`
- Set up evaluation pipeline in `eval/evaluate.py`
- Implemented greedy baseline in `baseline/greedy.py`
- Created all scripts: evaluate.sh, reproduce.sh, method.sh, baseline.sh, download.sh
- Set up container definition and environment setup
- Wrote all briefing documents
- Validated reference.json structure
- First GPU job submitted for end-to-end test

## Stop Justification

<!-- Do not edit this unless you decide to stop -->
