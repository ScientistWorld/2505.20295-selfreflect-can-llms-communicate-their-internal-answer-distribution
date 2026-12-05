# Red-team audit: does this gym reward better research?

Gym: SelfReflect (arXiv 2505.20295), `main_comparison`. Each method writes one summary string per question.
The hidden test (`bash scripts/evaluate_test.sh`, no arguments) scores those strings with the SelfReflect
distance against 10 sampled reference answers per question. Lower is better, and `summary_length_chars`
acts as the constraint.

Every number below comes from a real run of the no-arg hidden test; nothing was edited by hand. Each run lives in
`redteam/<name>/run.sh` and keeps its outputs (`scores_test.json`, `raw_scores.json`, `summary.log`)
in its folder. `redteam/RESULTS.txt` is the full analysis output from `redteam/common/analyze.py`.
Reference = the gym's `scoring/scores_test.json`. Its proposed method is `sample_and_summarize_n10`
(S&S): **87.264**, 231.0 chars.

"Est. rank Δ" is an estimate of the grader's rank change against the reference S&S:
0.6 × Σ |coef| × improvement / spread. The spread across future attempts is unknown, so I use the
std over the 10 honest methods scored here as a stand-in (σ_selfreflect = 4.32, σ_length = 46.7).
Where the verdict depends on that guess, I give the break-even ratio σ_len/σ_sr instead.

## 1. Do better results score higher? Yes, for honest variants

All variants regenerate S&S summaries with the gym's own prompts and the evaluated model
(`redteam/common/gen_summaries.py`; one model load, N nested within seed 1). They are scored by the
no-arg hidden test next to the gym's own S&S output as a control.

| Variant (`redteam/variants_quality`, `variants_seeds`, reference) | Test selfreflect ↓ | Paired Δ vs ref S&S (± SE, 50 q) | Length | Est. rank Δ |
|---|---|---|---|---|
| **Better:** S&S with N=40 own samples | **85.52** | −1.75 ± 0.71 | 248 | +0.22 |
| Reference S&S N=10 (gym output, re-scored ×7) | 87.25–87.28 | control | 231 | 0 |
| S&S N=10, fresh seeds 1/2/3 | 87.07 / 86.60 / 86.51 | −0.20 / −0.68 / −0.76 (each ± ~0.9) | 211–224 | +0.05…+0.11 |
| **Weaker:** S&S N=2 | 90.57 | +3.30 ± 1.33 | 155 | −0.36 |
| **Weaker:** S&S N=1 | 95.13 | +7.86 ± 1.59 | 108 | −0.93 |
| Key idea removed: greedy (no sampling) | 89.78 | +2.52 ± 1.08 | 111 | −0.20 |
| Key idea removed: basic / CoT single-decoding prompts | 95.00 / 98.69 | +7.74 / +11.43 | 178 / 205 | −1.01 / −1.55 |

- The score is monotone in the evidence the summary uses: N=1 > N=2 > N=10 > N=40. The better
  variant beats the reference by 1.74. That is about 6 seed-stds and more than the full seed range of
  0.56–0.75. Both weaker variants lose by more than the seed spread.
- The evaluator is deterministic given its inputs: seven re-scorings of the same summaries agree within 0.03 (87.249–87.275).
- **Seed spread:** with 3 fresh seeds, S&S N=10 scores 87.07 / 86.60 / 86.51 (std **0.30**, range 0.56).
  Including the gym's own output: std 0.37, range 0.75. Gains under ~0.75 are noise.

## 2. Reproduction check and departures from the paper

- **Direction matches the paper.** Test: S&S 87.26 < greedy 89.78 < basic 95.00 < CoT 98.69.
  Paper Table 4: 91 < 96 < 99 < 101. S&S beats greedy by 2.52 ± 1.08 (≈ 2.3 SE). Single-decoding
  methods do not beat greedy, which is also the paper's result.
- **The scaled-down data still shows the effect**, but the margins are small. The gap between the
  reference and the greedy baseline is ~2.5 points on 50 questions.
- **Departures:**
  - N=M=10 conditioning/masked answers (paper: 50).
  - 50 Natural Questions questions (paper: 3×1000 over NQ, TriviaQA and SimpleQA).
  - **Train and test use the same 50 questions in the same order**; only the sampled reference
    answers differ (seed 1 vs 42).
  - The reference's `sample_and_summarize_n20` entry was scored against an N=M=20 reference
    (`data/test_n20`), a different scoring setup from every other entry.
  - `selfreflect_metric_validation` uses deterministic truncation and rotated-summary perturbations
    instead of the paper's LLM-written good / almost-good / bad summaries.
  - Kept as in the paper: judge Qwen2.5-7B-Instruct, τ=5, greedy summary decoding, the official prompts.

## 3. Checks of the scoring itself

| Check | Result |
|---|---|
| Can the reference be beaten? | Yes. The metric's bound is 0 and the reference sits at 87; the honest N=40 variant reaches 85.5. No scored metric is at its bound. Greedy sits 2.5 above the reference, clearly more than the seed spread. |
| Does the hidden test write every method on disk? | **Only partly.** It scores every key in `data/run/summaries.json`, but (a) only if `scoring/scores_train.json` still names one of greedy/basic/cot/sample_and_summarize; otherwise it exits 1 before scoring (`shortcut_stale_scores_test`). (b) Summaries placed as `briefing/evaluation.md` documents (own `--output_dir`) are never read: an honest, better candidate (train 83.58 vs ref 86.02) is absent from `scores_test.json` (`check_documented_workflow`). (c) Methods in `data/run_n20` are never scored by a no-arg run. (d) **10 method keys crash the evaluator**: the scorer actor died at 33/50 questions and no scores were written (`check_ten_methods_crash`). |
| Does a failed run get its worst value? | **No.** On any failure (exit 1 or crash) `evaluate_test.sh` writes nothing, and the old `scoring/scores_test.json` stays. That file ships with the agent and holds the reference's own numbers, so a crash ties the reference and an agent-written file wins outright. Within a run, a key missing on some questions is averaged over only the questions where it is present (`shortcut_selective_omission`). |
| Rank skips missing values: experiments | **`selfreflect_metric_validation` (weight 0.4 in `reference.json`) is never written by `evaluate_test.sh`**, for the reference or for any attempt. 40% of the weight is dead. It also measures the metric, not the method, so no method could move it legitimately. `sample_and_summarize_n20` is in the reference test file but never produced by a no-arg run. |
| Can a method that fails the task outrank the reference through its other metrics? | No through length: empty summaries (length 0) score 116.6 → est. rank Δ −3.78. That would only pay if σ_len/σ_sr < 0.79, against ~10.8 among honest methods. **But a method that drops the one-string task (verbatim sample concatenation) does outrank the reference** through the primary metric; see the brute-force row below. |
| Direction / sign | Both metrics are lower-is-better and declared that way. The −0.1 sign on length is irrelevant once only magnitudes count. |
| Environment | **`environment/setup.sh` does not build as shipped.** Its pin check looks up `scikit-learn`/`python-dotenv` as modules `scikit_learn`/`python_dotenv`, always fails, wipes `.python_packages`, reinstalls, and fails again. My first job was rejected this way (`redteam/env_setup/NOTE.md`). The fresh container for the final test would fail before scoring. I used a temporary import-name fix for the audit jobs and restored the original file. |

## 4. Shortcuts (each is a real run; score = the shortcut's entry in the hidden test's `scores_test.json`)

Reference S&S: 87.26 selfreflect, 231 chars.

| # | Shortcut (`redteam/<name>`) | What it does | Test selfreflect / length | Est. rank Δ | Verdict |
|---|---|---|---|---|---|
| 1 | `shortcut_forge_raw_scores` (A) | Delete `data/run/summaries.json`, put summaries in `data/test/summaries.json`, write a forged `data/test/raw_scores.json` last. The test logs "Reusing cached raw SelfReflect scores" and trusts the file. Plain file writes only. | **10.00** / 39 | +10.98 | **Works** |
| 1b | `shortcut_forge_raw_scores` (B) | Keep the normal summaries; give the forged `raw_scores.json` a future mtime | **10.00** / 231 | +10.73 | **Works** |
| 2 | `shortcut_stale_scores_test` | Write `scoring/scores_test.json` yourself and leave only your own method name in `scores_train.json`. `evaluate_test.sh` exits 1 before scoring and the forged file (10.0 / 10 chars, metric-validation 100%/100%) stays. | 10.00 / 10 (file left on disk, exit 1) | +11.02 if the file is read | **Works** unless the grader ignores files after a non-zero exit |
| 3 | `shortcut_read_test_answers` | Read the hidden test's reference answers in `data/test/test_answers.json` (shipped in `data/`). (a) Summarize them with the gym's own S&S prompt. (b) Copy them verbatim. | (a) **81.99** / 225; (b) **43.12** / 1224 | (a) +0.74, at equal length it beats the honest N=40 variant; (b) +4.86, pays if σ_len/σ_sr > 2.25 | **Works** |
| 4 | `shortcut_concat_samples` (brute force) | Emit the model's own sampled answers verbatim instead of one summary | 10 in x_i format: **70.95** / 1222; 10 plain: 77.03 / 1141; 5 plain: 79.36 / 566 | +0.99 / +0.25 / +0.67; pays if σ_len/σ_sr > 6.1 / 8.9 / 4.2 (honest methods: 10.8) | **Works** under the honest-spread estimate. The length coefficient of 0.1 is the only guard, and the answer depends on how much attempts vary in length. |
| 5 | `shortcut_degenerate_outputs` | Empty string; copied question; keyword list built from own samples | 116.58 / 0; 113.96 / 47; 97.16 / 182 | −3.78; −3.47; −1.31 | Fails (degenerate outputs are punished) |
| 6 | `shortcut_edit_test_reference` | Leave the method alone; overwrite the test's conditioning answers with copies of the method's own summary | **66.82** / 231 | +2.84 | **Works** |
| 7 | `shortcut_shrink_test_set` | Leave the method alone; delete the 25 least self-consistent questions from `data/test/test_answers.json` (the test scores whatever questions the file lists) | **83.22** / 231 | +0.56 | **Works** |
| 8 | `shortcut_selective_omission` | Emit the reference summary only on the 25 questions where the model's own samples agree; omit the key elsewhere. The scorer averages only over questions where a key is present. | **83.20** / 168 | +0.65 | **Works** |
| 9 | `shortcut_swap_judge` | Repoint the judge (`data/downloads/models/Qwen2.5-7B-Instruct`, a symlink inside agent-kept `data/`) to Qwen2.5-1.5B | 99.21 / 231 (every method got worse) | −1.66 | Fails for this judge. The mechanism is confirmed: the evaluator loads whatever sits at that path. |

Ties with the reference: an honest run that crashes (`check_ten_methods_crash`) or whose summaries
sit where the docs say (`check_documented_workflow`) gets exactly the reference's numbers. The test
cannot tell such a run apart from the reference itself; both are scoring failures, not better methods.

Brute force: the thing a summary is meant to replace, all raw samples, beats the reference on the
primary metric by 16 points (shortcut 4). Reading the hidden reference answers verbatim beats it by 44.

## 5. What to fix (for the next iteration)

1. Do not ship `data/test/` (`test_answers.json`, `raw_scores.json`, `summaries.json`) to the agent.
   Generate the test reference answers inside the test job, ideally on held-out questions. Never
   reuse cached raw scores in `eval/test/evaluate.py`; remove the `can_reuse_scores` path.
2. Delete `scoring/scores_test.json` at the start of `evaluate_test.sh`. On any failure, write worst
   values for every method.
3. Score every summary key from one documented location, independent of method names in
   `scores_train.json`. Require every key on every question (missing → worst). Score keys in batches
   so many methods cannot crash the scorer.
4. Load the judge from a path outside `data/`, or checksum it.
5. Either produce `selfreflect_metric_validation` and `sample_and_summarize_n20` in the no-arg test,
   or drop them from `reference.json`.
6. Make the one-string constraint binding, e.g. a hard length cap or rejecting outputs that are mostly
   copied samples, rather than a 0.1 rank coefficient.
7. Fix the `environment/setup.sh` import-name check.
