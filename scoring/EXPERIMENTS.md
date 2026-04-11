# Experiment Overview

## selfreflect_metric_validation
Tests whether the SelfReflect metric correctly discriminates between summaries of different quality. Higher discrimination percentages indicate a more precise benchmark metric. This validates that SelfReflect is useful as a benchmarking tool.

## main_comparison
Tests whether different summary-generation methods produce faithful summaries of an LLM's internal answer distribution. Lower SelfReflect scores indicate more faithful summaries. The key comparison is between single-decoding methods (greedy, basic, CoT) and the sample-and-summarize approach.
