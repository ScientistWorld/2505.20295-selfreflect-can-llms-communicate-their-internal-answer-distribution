# Reproduction Checklist

## Briefing
- [x] `briefing/problem.md`
- [x] `briefing/evaluation.md`
- [x] `briefing/method.md`
- [x] `briefing/overview.md`

## Method And Eval
- [x] Official Apple implementation cloned into `method/ml-selfreflect`
- [x] SelfReflect judge re-implemented in `eval/train/` and `eval/test/` (no shared code), checked against the official computation
- [x] Methods as `method/<name>/summarize.py` / `baseline/<name>/summarize.py`, model access through `data/selfreflect_api.py`
- [x] Hidden test on 300 held-out NQ-open / TriviaQA / SimpleQA questions; train on 150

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
