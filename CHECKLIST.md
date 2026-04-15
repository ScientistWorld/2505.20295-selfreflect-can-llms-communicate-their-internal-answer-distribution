# Reproduction Checklist

## Briefing
- [x] `briefing/problem.md`
- [x] `briefing/evaluation.md`
- [x] `briefing/method.md`
- [x] `briefing/overview.md`

## Method And Eval
- [x] Official Apple implementation cloned into `method/ml-selfreflect`
- [x] Official SelfReflect pipeline vendored into `eval/src/selfreflect`
- [x] `eval/evaluate.py` writes workspace-compatible `scoring/scores.json`
- [x] Local dataset loader added for offline Natural Questions access

## Environment
- [x] `environment/container.def`
- [x] `environment/setup.sh`
- [x] `scripts/download.sh`

## Scoring
- [x] `scoring/reference.json`
- [x] `scoring/TARGETS.md`
- [x] `scoring/CONSTRAINTS.md`
- [x] `scoring/DIRECTION.md`
- [x] `scoring/EXPERIMENTS.md`
- [x] `scoring/scores.json` refreshed with paper-aligned run

## Runs
- [x] Legacy reduced run reached `method_runs`
- [x] Paper-aligned Qwen2.5-7B + Natural Questions run submitted
- [x] `core_claim` confirmed from paper-aligned results
- [x] Stretch `sample_and_summarize_n20` run completed
