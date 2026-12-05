# Verification Report (iteration 11, hardening)

- The hidden test and train evaluators were rebuilt (see `HARDENING.md`, `DESIGN_NOTES.md`). They were
  verified on CPU against a direct re-implementation of the official per-task SelfReflect loop (agreement
  to 1e-4, official tokenisation checked at run time) and run on GPU end to end (job `d57e4efa-8c4`).
- Reproduction on the hidden test (300 questions): Sample & Summarize N=10 92.23 and N=20 91.33 are better
  than greedy 96.89; basic 100.51 and CoT 102.14 do not beat greedy. Paper Table 4 (Qwen2.5-7B): 91, 90,
  96, 99, 101. Train (150 questions) gives the same ordering.
- `python3 validate.py` passes.
- Milestone: core_claim_plus.
