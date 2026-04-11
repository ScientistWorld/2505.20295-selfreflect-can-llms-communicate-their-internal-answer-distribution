# Scientist Constraints

## Model
The scientist must use **Qwen2.5-1.5B-Instruct** as both the model under evaluation and the judge LLM. The paper evaluates 20+ models, but for reproducibility and efficiency, only this model is provided. The scientist may NOT:
- Switch to a different model architecture or size (e.g., Qwen2.5-7B, Llama, Phi)
- Use a different pretrained checkpoint of the same model
- Use an instruction-tuned vs. base model variant for evaluation

The scientist MAY modify:
- The summary generation prompt or strategy
- The number of samples used in Sample & Summarize
- The temperature or sampling parameters

## Data
The scientist must use only the provided **GSM8K test split** as the question dataset. This is a reasonable proxy for the paper's Natural Questions / TriviaQA / SimpleQA datasets (which could not be downloaded due to disk constraints on the cluster). The scientist may NOT:
- Use different QA datasets (Natural Questions, TriviaQA, SimpleQA, etc.)
- Use training splits for evaluation
- Augment the question set with external data

## Evaluation Protocol
The scientist must compute SelfReflect scores using the provided `SelfReflectCalculator` class in `eval/selfreflect_metric.py`. The scientist may NOT:
- Replace the SelfReflect metric with a different evaluation method
- Use LM judges or human evaluation as the primary metric
- Evaluate on fewer than 50 questions for any reported result

## Problem Formulation
The scientist must work within the paper's problem space: generating a single string that faithfully summarizes an LLM's internal distribution over possible answers. The scientist may NOT:
- Use multiple output strings per query
- Require user interaction or clarification
- Post-process answers after generation to "fix" the summary

## Compliance Checklist
- [ ] Model used is exactly Qwen2.5-1.5B-Instruct (not a different model)
- [ ] Dataset is GSM8K test split (not a different dataset)
- [ ] SelfReflect metric from eval/selfreflect_metric.py is used (not a replacement metric)
- [ ] At least 50 questions evaluated per reported result
- [ ] Single-decoding methods score ≤ greedy to confirm the core claim
- [ ] Sample & Summarize scores < single-decoding to confirm the method works
