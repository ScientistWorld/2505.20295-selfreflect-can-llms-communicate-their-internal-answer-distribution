# Experiment Overview

## main_comparison
Compare several ways of producing one summary string for the same model's answer distribution on open-ended question answering. The experiment asks whether explicit sampling helps produce a more faithful summary than single-decoding approaches, while also tracking how verbose the summaries are. The minimum reproducible comparison is `greedy`, `basic`, `cot`, and `sample_and_summarize_n10`; `sample_and_summarize_n20` is the same experiment's stretch setting when budget allows.

## selfreflect_metric_validation
Reference-only experiment from the paper showing that SelfReflect distinguishes good summaries from bad ones in controlled interventions. This workspace does not currently package the proprietary summary-generation setup needed to reproduce that table.
