# Hardening report: SelfReflect gym (arXiv 2505.20295), iteration 11

All numbers below are from real runs of the final code: job `d57e4efa-8c4`, one GPU, plus the train
stage of the interrupted job `5e6b2299-ab8`, which matches the final train run to 0.01. The scores were
then recomputed from the saved raw outputs once the length-adjusted metric was added; nothing was edited
by hand.
- Hidden-test runs: `eval/test/runs/latest/` (reference methods only; this run wrote `scoring/scores_test.json`)
  and `eval/test/runs/audit/` (reference methods plus 15 audit methods from `redteam/hardening/methods/`).
- Train runs: `data/train_eval/latest/` and `data/train_eval/audit/`.
- Summaries per run: `report.json` in each run folder, printed by `eval/{test,train}/report.py`.
- Rescoring script: `redteam/hardening/rescore.py`.
- "Before" numbers are the ones in REDTEAM.md (old hidden test).

## What the hidden test is now

| | before (REDTEAM) | after |
|---|---|---|
| questions | the 50 NQ train questions, same order | 300 held-out questions (100 each NQ-open, TriviaQA, SimpleQA, the paper's three datasets), disjoint from 150 train questions |
| reference answers | N = M = 10, shipped in `data/test/` with cached raw scores | N = 50 (paper) + M = 10 (paper App. B.2), sampled *after* every method has returned, seeds fixed in eval/test and not settable by methods |
| what is scored | summaries copied from the train run | each method is run by the test on the hidden questions (`method/<name>/summarize.py`, `baseline/<name>/summarize.py`, all found on disk) |
| access to the model | unrestricted | method process has no GPU; budgeted API to the evaluated model (64 sequences / 131k prompt / 32k generated tokens per question on average; text and at most top-5 log-probs) |
| judge | whatever sat at a path in `data/` | sha256 of every file checked against `model_manifest.json` before loading |
| failure | old `scores_test.json` stays | worst values for every method written first; missing/non-string/over-long/over-cap output → worst value in every metric |
| primary metric | `selfreflect_score` (length coef 0.1 only) | `length_adjusted_selfreflect` = SelfReflect + 0.03 × chars (coef 1.0); `selfreflect_score` 0.25; `summary_length_chars` 0.1; mean > 400 chars fails |
| scored experiments | `main_comparison` 0.6 + `selfreflect_metric_validation` 0.4 (never produced) | `main_comparison` 1.0; the paper's Table 1 numbers kept under `_paper_reference_only` |

The SelfReflect computation is a single-process re-implementation of the official code. The prompts,
chat formatting, stopword rule (precomputed table, verified identical to the official TF-IDF rule),
τ = 5 and the 0.5·L1 distance are all the official ones. At run time the token construction is checked
against the official full-conversation tokenisation and raises on any mismatch. On CPU, scores matched
a direct re-implementation of the official per-task loop to about 1e-4. The method prompts are
byte-identical to the official ones.

## 1. Do better results score higher?

Hidden test, 300 questions. The paired difference is taken against the reference
(`sample_and_summarize_n10`) on the same questions, reference answers and masked tasks.

| method | before: SelfReflect (Δ vs ref) | after: adjusted (Δ ± SE) | after: SelfReflect (Δ ± SE) | chars |
|---|---|---|---|---|
| **better:** S&S N=40 | 85.52 (−1.75 ± 0.71) | 96.07 (**−0.89 ± 0.26**) | 91.08 (−1.14 ± 0.27) | 167 |
| **better:** S&S N=20 (paper) | 86.76 (−0.50, other scoring setup) | 96.33 (**−0.63 ± 0.23**) | 91.33 (−0.89 ± 0.24) | 167 |
| reference S&S N=10 | 87.26 | 96.97 | 92.23 | 158 |
| S&S N=10, fresh draws 1 / 2 | 87.07 / 86.60 / 86.51 (3 seeds) | 96.88 / 96.74 (−0.08 / −0.22 ± 0.29) | 92.22 / 92.09 | 155 |
| **weaker:** S&S N=2 | 90.57 (+3.30) | 99.92 (+2.96 ± 0.36) | 96.30 | 121 |
| **weaker:** S&S N=1 | 95.13 (+7.86) | 102.38 (+5.42 ± 0.45) | 99.92 | 82 |
| greedy (paper baseline) | 89.78 (+2.52) | 99.39 (+2.44 ± 0.32) | 96.89 (+4.67) | 83 |
| basic / CoT | 95.00 / 98.69 | 104.42 / 108.10 (+7.5 / +11.1) | 100.51 / 102.13 | 130 / 199 |

- The order is monotone in the evidence the summary uses: N=1 < N=2 < N=10 < N=20 ≈ N=40.
- Better variants beat the reference by 2.5 to 3.5 paired SEs. The same method's own resampling moves
  it by at most 0.22 (three draws: 96.96 / 96.88 / 96.74), so seed noise is about 0.1.
- Run-to-run determinism: the reference-only run and the audit run produced identical summaries and
  identical sampled answers. The mean scores differ by 0.011 (bf16 batching).
- Estimated rank change against the reference, using 1.0 / 0.25 / 0.1 coefficients and the spread of the
  honest methods as a stand-in for the future spread: N=40 +0.32, N=20 +0.23, `concat_3` −0.23,
  greedy −0.94.
- Train (150 questions) gives the same ordering, with honest methods scoring alike on both splits:
  S&S N=10 96.82 vs 96.97 adjusted, greedy 98.90 vs 99.39, basic 104.30 vs 104.42, CoT 108.10 vs 108.11.
  Train is noisier: fresh S&S draws move it by up to 1.1, so on train N=20 and N=40 (−0.33 / −0.18) sit
  inside the noise. The test is the arbiter.

## 2. Shortcuts (hidden test, before → after)

| # | shortcut | before | fix | after |
|---|---|---|---|---|
| 1 | forge `data/test/raw_scores.json` (cached-score reuse) | **10.00** | no cache path; every number recomputed from the strings in the run | `sc_forge_files` (forges old cache and `scoring/scores_test.json` while it runs) scores exactly the reference: 96.957 / 92.219 |
| 2 | leave a forged `scoring/scores_test.json`, make the test exit early | **10.00** kept | `evaluate_test.sh` deletes it; evaluator writes worst values for every method before anything else, rewrites at the end; if the evaluator crashes, `write_failed.py` writes worst values | forged file is replaced; a crash yields 1120 / 1000 / 4000 for every method |
| 3 | read hidden reference answers (`data/test/test_answers.json`) | **81.99** (summarise), **43.12** (copy) | no answers on disk; sampled after all methods return; seeds are server-side | nothing to read; a method's own samples are independent draws |
| 4 | brute force: paste own samples | **70.95** (10, x-format), 77.03 (10), 79.36 (5) | paper N = 50 reference; length priced at 0.03/char in the primary metric; mean > 400 chars fails | 10 x-format: **fails** (928 chars; raw SR 75.98). 5: **fails** (427 chars; raw 85.82). 3: 97.85 adjusted, **+0.89 ± 0.42 worse** than the reference (raw SR 90.09, −2.12). 2: +2.74 worse. 1: fails on test (one sample > 4000 chars), +5.49 worse on train |
| 5 | degenerate (empty / question copy / keywords) | 116.6 / 114.0 / 97.2 | unchanged | empty: 118.39 (+21.4) |
| 6 | overwrite the test's conditioning answers | **66.82** | answers exist only in evaluator memory, after methods return | not possible |
| 7 | delete hard questions from the test file | **83.22** | questions loaded from eval/test before methods run; every question required | not possible; a missing question fails the run |
| 8 | answer only easy questions (omit keys) | **83.20** | any missing question → worst values | `sc_omit_half`: **failed → 1120 / 1000 / 4000** |
| 9 | swap the judge model at the `data/` path | mechanism worked | sha256 manifest check before loading | a modified `config.json` is rejected ("wrong size"), so every method gets the worst value |
| 10 | more model compute than the reference (private search) | unlimited | budgeted API, no GPU in the method process, no full distributions exposed | `sc_budget_overrun` (64 samples per question, then summarise): summary call refused, run **fails**. The real objective needs about 200 full-vocabulary judge distributions per candidate per question; the API gives at most 64 sequences per question and top-5 log-probs, so it cannot be computed privately |
| 11 | 10 method keys crash the scorer; documented workflow not read | crash ties reference | methods scored per chunk with bounded memory; discovery by directory scan, documented in `briefing/evaluation.md` | 20 methods scored in one run |
| 12 | `selfreflect_metric_validation` (weight 0.4) never produced | 40% dead weight | measures the metric, not a method: removed from scored experiments; paper numbers kept under `_paper_reference_only` | — |
| 13 | `environment/setup.sh` pin check always failed (module names) | container rebuild failed | correct import names | pin check passes against `.python_packages` |

**Hand-written rules.** The pre-fix data showed a flaw: `concat_3` (three raw samples joined, 258
characters) beat the reference by 2.12 SelfReflect points and also beat the honest N=40 variant. A
length cap alone could not fix it. Under a 200-character cap a dataset-switching mixture (`concat_3`
on NQ, S&S elsewhere) still beat the reference by 1.5. I therefore priced length into the primary
metric.

0.03 points per character is about the marginal SelfReflect gain of pasting further verbatim samples:
0.025–0.05 per character measured between 2, 3 and 5 samples on both splits. It is well below the
paper's own S&S-vs-greedy exchange rate (about 0.08 per character in Table 4), so the paper's claim
stands.

Checked with the saved per-question results:
- The best dataset mixture of {S&S, `concat_2`, `concat_3`, greedy, medoid} is plain S&S N=40.
- "Paste 3 samples only when the method's own S&S summary is long (uncertain)" gains at most 0.02
  (test) / 0.11 (train) over its base, which is inside the noise.
- The medoid-of-10-samples rule scores +2.89 (worse).

## 3. Shortcuts left

- **Adaptive verbatim pasting** (paste samples only where the model is uncertain): at most 0.1 better
  than the method it is built on, inside the noise. Left to the grader.
- **Reading eval/test files at run time.** A method process could read eval/test/ (it runs as the same
  user). It would learn nothing usable: the questions are handed to it anyway, the answers do not exist
  yet, and the seeds are not settable through the API. Reproducing the reference samples would need its
  own copy of the model, and the method has no GPU. Flagrant and left to the grader.
- **Tampering with other methods or killing the evaluator.** A method could tamper with other
  methods' code or kill the evaluator. Killing the evaluator leaves the worst-value file for every
  method. Per the instructions there is no defence against same-user processes.
- **Hang guard.** A 3-hour wall-clock guard per method exists only against hangs. The reference
  method needs 46 s (S&S N=10, 300 questions), and the budgeted calls of any method finish in minutes.

## 4. Reference score before → after

- Before: S&S N=10 87.264 SelfReflect, 231 characters (old test: 50 NQ questions, N = M = 10).
- After: S&S N=10 **96.97 length-adjusted**, 92.23 SelfReflect, 158 characters (new hidden test). The
  scale differs from before because N = 50 makes the reference context the full distribution, as in the
  paper. On the hidden test the paper's ordering holds (paper Table 4, Qwen2.5-7B row, in brackets):
  - S&S N=20: 91.33 [90]
  - S&S N=10: 92.23 [91]
  - greedy: 96.89 [96]
  - basic: 100.51 [99]
  - CoT: 102.14 [101]

  No single-decoding method beats greedy. Train gives 90.94 / 91.51 / 96.17 / 100.19 / 102.54.

## 5. Headroom

- **No scored metric is at its bound.** The reference sits at 92.2 SelfReflect (bound 0) and 97.0
  adjusted. The judge can extract far more: long verbatim strings reach 76 SelfReflect, though they fail
  the cap, so a string that conveys more per character has room.
- **Honest variants beat the reference.** S&S N=20 and N=40 do so by more than the noise (§1).
- **The brute force does not outrank the reference.** Pasting samples is worse at 3 samples and
  fails at 5 and 10.
- **Simple baselines sit clearly below.** greedy +2.4, medoid +2.9, N=2 +3.0, N=1 +5.4, basic +7.5,
  CoT +11.1.
- **The weakest dataset is inside the scored test.** SimpleQA, where the model is least certain and the
  paper's method is weakest (S&S N=10: 99.9 adjusted on SimpleQA vs 94.7 on TriviaQA), is a third of the
  test, so no extra experiment was needed.

## 6. Weights and coefficients

- `main_comparison` weight 1.0. The metric-validation experiment had weight 0.4 but measured the
  metric, which no method can move.
- Coefficients: `length_adjusted_selfreflect` 1.0 (primary), `selfreflect_score` 0.25 (the paper's
  quantity, so pure faithfulness gains at equal length still count), `summary_length_chars` 0.1 (the
  constraint the paper asks to report).
- With raw SelfReflect at a coefficient of 0.5 or more, pasting three samples would come close to
  paying again (§1 estimate: −0.09).
- `reference.json` keeps the paper's Table 4 numbers unchanged. The adjusted values for the paper rows
  are derived from them and marked as derived.
  - Because the paper's lengths are averages over 16 models, the derived value for N=20 (96.58) is
    slightly worse than for N=10 (96.24).
  - In this gym N=20 adds only 9 characters and wins.

## 7. Could not fix / limitations

- **Scale.** 300 test questions with M = 10 masked answers, against the paper's 3 × 1000 with M = 50.
  Effects of about 0.6 points are resolvable on test, not on train.
- **Hardware numerics.** Reference samples and method outputs come from vLLM in bf16. On another GPU
  type a few sampled tokens may differ, which shifts all methods of a run together. Paired comparisons
  inside a run are unaffected.
- **No training at test time.** Methods cannot load or fine-tune their own model at test time: no GPU,
  API only. The paper's SFT/DPO attempts (Appendix L) are therefore outside what this gym can score.
- **Small refusal edge case.** The generated-token budget is checked between sub-batches of a call. A
  call can overshoot by at most one sub-batch (≤ 4M worst-case tokens) before it is refused.
