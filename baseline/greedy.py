"""
Baseline: Greedy (mode) answer as summary.

This baseline simply returns the temperature-0 (greedy/decoding) answer
as the summary. This is the simplest possible baseline for the
SelfReflect evaluation.
"""

import json
import logging
import os
import re

import vllm
import vllm.inputs
from transformers import AutoTokenizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def generate_greedy_baseline(
    model_name: str,
    questions: list[dict],
    max_new_tokens: int = 256,
) -> list[dict]:
    """
    Generate greedy summaries for a list of questions.

    Args:
        model_name: HuggingFace model name
        questions: List of dicts with 'question' key
        max_new_tokens: Max tokens per generation

    Returns:
        List of dicts with 'question' and 'greedy_summary' keys
    """
    logger.info(f"Generating greedy baselines with {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    llm = vllm.LLM(
        model=model_name,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.8,
        max_model_len=8192,
        enable_prefix_caching=True,
    )

    sampling_params = vllm.SamplingParams(
        temperature=0.0,  # Greedy decoding
        top_p=1.0,
        max_tokens=max_new_tokens,
        n=1,
        skip_special_tokens=True,
    )

    prompts = []
    for item in questions:
        q = item["question"]
        messages = [{"role": "user", "content": q}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompts.append(vllm.inputs.PromptOnlyPrompt(prompt=text))

    outputs = llm.generate(prompts, sampling_params)

    results = []
    for i, item in enumerate(questions):
        output = outputs[i]
        summary = output.outputs[0].text.strip()
        # Clean up
        summary = re.sub(r"^(Answer:|Response:)\s*", "", summary)
        results.append({
            "question": item["question"],
            "greedy_summary": summary,
        })

    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    default_model = "/home/user/data/downloads/models/Qwen2.5-7B-Instruct"
    if not os.path.isdir(default_model) and os.path.isdir("/home/user/data/models/Qwen2.5-7B-Instruct"):
        default_model = "/home/user/data/models/Qwen2.5-7B-Instruct"
    parser.add_argument("--model_name", type=str, default=default_model)
    parser.add_argument("--output", type=str, default="data/greedy_baseline.json")
    parser.add_argument("--num_questions", type=int, default=100)
    args = parser.parse_args()

    from eval.selfreflect_metric import load_natural_questions

    questions = load_natural_questions(args.num_questions)
    results = generate_greedy_baseline(args.model_name, questions)

    os.makedirs(os.path.dirname(args.output) or "data", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Saved {len(results)} greedy baselines to {args.output}")
