# Paper's Method

## Key Contribution

The paper introduces **SelfReflect**, an information-theoretic metric that measures how faithfully a single text summary represents an LLM's internal distribution over possible answers. The metric is grounded in the theory of predictive sufficiency: a good summary should contain the same information about future answers as the actual sample set.

## Approach

### Theoretical Foundation

The paper formalizes an ideal summary S of samples A^(1:N) as one that satisfies:
  I{A^(1:N); B} = I{S; B}

where B is a subsequent sample from the same LLM. This is equivalent to requiring that the summary is a **predictive sufficient statistic** of the samples for future answers.

Proposition 3.2 shows this is equivalent to: for every masked word position i, the probability distribution over the masked word given the summary should match that given the samples:
  p(B_i | S, B_{-i}) = p(B_i | A^(1:N), B_{-i})

### SelfReflect Metric

The SelfReflect metric operationalizes this by:
1. **Conditioning context**: Either the summary S OR the concatenated N samples A^(1:N)
2. **Test context**: The masked-out answer B with one word replaced by "_"
3. **Judge**: A second LLM (LLM_J) predicts the probability distribution over vocabulary for the masked word in both conditions
4. **Distance**: 1-Wasserstein distance (L1 between softmaxed logit vectors) between the two distributions
5. **Aggregation**: Average over all masked words, test answers, and questions

The temperature τ=5 is applied to the judge's logits before softmax to flatten the distribution and capture synonyms better.

### Summary Generation Methods Tested

1. **Greedy**: Return the temperature-0 (mode) answer as the summary
2. **Basic**: Prompt the model to "summarize all possible answers"
3. **Chain-of-Thought (CoT)**: Prompt for reasoning about possibilities, then summarize
4. **Sample & Summarize**: Sample N answers, feed them back as context, ask the model to summarize

### Main Findings

- **Single-decoding methods fail**: Despite various prompting strategies (basic, CoT), LLMs cannot generate summaries that faithfully reflect their internal uncertainty without explicit sampling
- **Sample & Summarize succeeds**: Explicitly sampling multiple answers and feeding them back enables faithful summaries
- **Metric validates well**: SelfReflect correctly discriminates good vs bad summaries in 98.77% of cases, significantly outperforming LM judges and other baselines on fine-grained comparisons
