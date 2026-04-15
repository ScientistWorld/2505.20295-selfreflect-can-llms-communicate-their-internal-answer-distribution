# Experiment Overview

## main_comparison

This is the executable gym target and the only experiment currently present in `scoring/scores.json`.

It compares candidate systems that produce a single text answer for each open-ended question while preserving information about the answer distribution of one fixed language model. All candidates are evaluated on the same question subset, the same cached reference answers, the same judge model, and the same preprocessing.

The primary metric rewards closer predictive agreement with the reference answer distribution. The length metric is a constraint so that simply emitting much longer text is not treated as a free improvement. Lower values are better for both reported metrics.
