# Reproduction Checklist

**STATUS: STOPPED — Container build infrastructure broken (not_possible)**

All 13+ container build attempts failed with "invalid character 's' after top-level value"
for every OCI registry tested. This is a cluster infrastructure issue, not a code problem.

## Briefing
- [x] `briefing/problem.md` (method-agnostic)
- [x] `briefing/evaluation.md` (method-agnostic)
- [x] `briefing/method.md`
- [x] `briefing/overview.md`

## Scoring
- [x] `scoring/reference.json` — paper's reported numbers
- [x] Workspace validated via `python validate.py`
- [ ] `scoring/scores.json` — reproduced numbers (**BLOCKED: no container build**)
- [ ] `scoring/TARGETS.md` — placeholders (needs actual run data)
- [ ] `scoring/CONSTRAINTS.md` — placeholders (needs actual run data)
- [ ] `scoring/DIRECTION.md` — placeholders (needs actual run data)

## Code
- [x] Evaluation code in `eval/` — complete, verified as real algorithm
- [x] Method implementation in `method/` — see eval/ (paper algorithm here)
- [x] Baseline implementation in `baseline/greedy.py`

## Scripts
- [x] `scripts/evaluate.sh`
- [x] `scripts/reproduce.sh`
- [x] `scripts/download.sh` (idempotent, size comment at top)
- [x] `scripts/baseline.sh`
- [x] `scripts/method.sh`
- [x] `scripts/run.sh`

## Environment
- [x] `environment/container.def` — written correctly, build fails due to infrastructure
- [x] `environment/setup.sh` — complete pip install list

## Data
- [x] GSM8K dataset at `/home/user/shared/datasets/gsm8k/`
- [x] Qwen2.5-1.5B-Instruct at `/home/user/shared/models/Qwen2.5-1.5B-Instruct/`

## Milestones
- [ ] `method_runs` — **BLOCKED**: No container can be built
- [ ] `core_claim` — **BLOCKED**
- [ ] `core_claim_plus` — **BLOCKED**
- [ ] `secondary_claims` — **BLOCKED**
- [ ] `majority` — **BLOCKED**
- [ ] `near_complete` — **BLOCKED**
- [ ] `full` — **BLOCKED**

**See MILESTONES.md Stop Justification for full details.**
