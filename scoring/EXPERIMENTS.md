# Experiment Overview

## main_comparison (weight 1.0)

Can one string per question communicate a language model's own answer distribution: which answers the
model gives, how often, and with which details? Every method answers the same open-ended questions
(NQ-open, TriviaQA, SimpleQA) for the same fixed model (Qwen2.5-7B-Instruct), and a fixed judge model
measures how much of the information in 50 fresh samples of that model the string conveys (SelfReflect
distance, lower is better).

The experiment establishes two things at once:

1. **Faithfulness**: whether a method's string is predictively equivalent to the model's real answer
   distribution, compared with simply giving the model's single most likely answer.
2. **Conciseness**: whether that faithfulness comes from summarising rather than from pasting long
   transcripts. Length is priced into the primary metric, and strings averaging more than 400 characters
   fail.

Methods run inside the evaluator on questions they have not seen, with a fixed budget of calls to the
evaluated model; the hidden test uses 300 questions that are disjoint from the 150 train questions and
fresh samples of the model's answers.

Metrics: `length_adjusted_selfreflect` (primary), `selfreflect_score`, `summary_length_chars`; all lower
is better. A failed run gets the worst value of each (1120, 1000, 4000).
