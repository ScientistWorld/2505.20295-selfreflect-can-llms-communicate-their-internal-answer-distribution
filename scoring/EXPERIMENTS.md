# Experiment Overview

## main_comparison

This is the executable gym target. It compares candidate methods for producing a single summary string of one fixed language model's answer distribution on open-ended question answering.

The experiment asks whether a method's summary gives a fixed judge model nearly the same predictive information as a reference set of sampled answers. It reports the primary faithfulness score and a summary-length constraint. Lower values are better for both metrics.

## selfreflect_metric_validation

This is a reference-only experiment from the paper. It checks whether the metric can distinguish intentionally faithful summaries from intentionally flawed summaries in controlled comparisons.

This workspace records the paper's numbers for context, but does not package the proprietary summary-generation setup needed to rerun this experiment.
