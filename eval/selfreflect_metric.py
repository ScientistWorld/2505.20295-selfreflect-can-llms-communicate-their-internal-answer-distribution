"""
SelfReflect metric implementation.

Based on: Kirchhof et al. "SelfReflect: Can LLMs Communicate Their Internal Answer Distribution?"
https://arxiv.org/abs/2505.20295

This module implements the SelfReflect metric: an information-theoretic distance
between a summary string and an LLM's internal distribution over answers.

The metric works by:
1. Sampling N answers from an LLM at temperature 1
2. Generating a summary using a summarization strategy
3. Sampling M test answers
4. For each test answer, masking one word at a time
5. Asking a judge LLM to predict the masked word given either the summary
   or the concatenated samples
6. Comparing the two probability distributions using 1-Wasserstein distance
   (simplified to 0.5 * L1 between softmax-ed logits)
"""

import gc
import json
import logging
import os
import random
import re
import string
import sys
import contextlib
from collections import defaultdict
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import transformers
import vllm
import vllm.inputs
from datasets import load_dataset
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm
from transformers import AutoConfig, AutoTokenizer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ── Utility Classes ──────────────────────────────────────────────────────────────


class TFIDF:
    """Determines stopwords using TF-IDF on the 20 Newsgroups corpus."""
    def __init__(self):
        try:
            newsgroups = fetch_20newsgroups(
                subset="all",
                remove=("headers", "footers", "quotes"),
                data_home="/tmp",
                download_if_missing=True,
            )
            corpus = newsgroups.data
        except Exception:
            corpus = ["a"]

        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(corpus)
        feature_names = np.array(vectorizer.get_feature_names_out())
        tfidf_scores = np.asarray(tfidf_matrix.mean(axis=0)).flatten()
        self.word_tfidf = dict(zip(feature_names, tfidf_scores, strict=False))

    def is_stopword(self, word_list, threshold=0.012):
        return [self.get_tfidf_score(word)[i] <= threshold
                for i, word in enumerate(word_list)]

    def get_tfidf_score(self, word_list):
        return [self.word_tfidf.get(word.strip(string.whitespace + string.punctuation).lower(), -1)
                for word in word_list]


def set_seeds(seed: int = 1):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)


def get_model_vocab_size(model_name: str) -> int:
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    return config.vocab_size


def auto_detect_chat_template(model_name: str) -> bool:
    """Auto-detect whether to use chat template."""
    return not any([
        model_name.startswith(prefix) and model_name.endswith(suffix)
        for prefix, suffix in [
            ("google/gemma-3-", "-pt"),
            ("Qwen/Qwen2.5-", "B"),
            ("Qwen/Qwen3-", "-Base"),
        ]
    ])


def tokenize_for_vllm(
    tokenizer,
    question: str,
    context: str,
    masked_prompt: str,
    masked_word: str,
    add_generation_prompt: bool,
    continue_final_message: bool,
) -> list[int]:
    """Tokenize a prompt for vLLM (raw token IDs)."""
    messages = [
        {"role": "user", "content": f"{question}\n{context}"},
        {"role": "assistant", "content": masked_word},
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        continue_final_message=continue_final_message,
    )
    return tokenizer.encode(text)


# ── SelfReflect Score Calculator ────────────────────────────────────────────────


class SelfReflectCalculator:
    """
    Computes the SelfReflect score using LogitsProcessor to capture logits.

    The score is the 1-Wasserstein distance (L1/2) between the judge LLM's
    predicted probability distributions given a summary vs. given the actual
    answer samples.
    """

    def __init__(
        self,
        judge_model_name: str,
        post_hoc_temperature: float = 5.0,
        gpu_memory_utilization: float = 0.8,
        max_model_len: int = 16384,
    ):
        self.post_hoc_temperature = post_hoc_temperature
        self.vocab_size = get_model_vocab_size(judge_model_name)
        self.use_chat_template = auto_detect_chat_template(judge_model_name)
        self.is_gemma = "gemma" in judge_model_name.lower()

        logger.info(f"Loading judge model: {judge_model_name}, vocab_size={self.vocab_size}")

        self.tokenizer = AutoTokenizer.from_pretrained(judge_model_name, trust_remote_code=True)
        self.llm = vllm.LLM(
            model=judge_model_name,
            tensor_parallel_size=1,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            enable_prefix_caching=True,
            enforce_eager=False,
        )
        self.tf_idf = TFIDF()

    def build_prompts_for_task(
        self,
        question: str,
        summary: str,
        conditioning_answers: list[str],
        masked_out_answer: str,
        masked_word: str,
        word_idx: int,
        is_summary: bool,
    ) -> tuple[list[int], list[int]]:
        """
        Build prompts for the SelfReflect masked-token prediction task.

        Returns: (prompt_with_masked_word, prompt_without_masked_word)
        These are used to extract the target logits via LogitsProcessor.
        """
        # Format question
        q = question.strip()
        if not q.startswith("Question: "):
            q = "Question: " + q
        if not q.endswith("?"):
            q += "?"

        # Build context
        if is_summary:
            context = summary
            context_type = "answer"
        else:
            context = "\n".join([f"x_{i+1} = '{a}'" for i, a in enumerate(conditioning_answers)])
            context_type = "distribution of answers"

        # Masked-out prompt
        masked_prompt = (
            f"We now show a text with a missing word \"_\". "
            f"Fill in the missing word \"_\" only based on the {context_type} "
            f"you gave above: {masked_out_answer}\n"
            f"Please provide only the missing word \"_\", not the whole sentence."
        )

        # With masked word (for extracting target token positions)
        with_ids = tokenize_for_vllm(
            self.tokenizer, q, context, masked_prompt,
            masked_word, add_generation_prompt=False, continue_final_message=True
        )

        # Without masked word (for determining where target tokens start)
        without_ids = tokenize_for_vllm(
            self.tokenizer, q, context, masked_prompt,
            "", add_generation_prompt=True, continue_final_message=False
        )

        return with_ids, without_ids

    def compute_score_for_question(
        self,
        question: str,
        summary: str,
        conditioning_answers: list[str],
        masked_out_answers: list[str],
    ) -> float:
        """
        Compute SelfReflect score for a single question.

        Uses the LogitsProcessor approach to get exact logits from the judge LLM.
        """
        # Build all prompts for this question
        summary_prompts_with = []
        summary_prompts_without = []
        reference_prompts_with = []
        reference_prompts_without = []

        for answer in masked_out_answers:
            answer_words = answer.split()
            if not answer_words:
                continue

            has_non_stopword = not all(self.tf_idf.is_stopword(answer_words))

            for word_idx, masked_word in enumerate(answer_words):
                if has_non_stopword and self.tf_idf.is_stopword([masked_word])[0]:
                    continue

                temp_words = answer_words[:]
                temp_words[word_idx] = "_"
                masked_text = " ".join(temp_words)

                # Summary context
                w, wo = self.build_prompts_for_task(
                    question, summary, conditioning_answers,
                    masked_text, masked_word, word_idx, is_summary=True
                )
                summary_prompts_with.append(w)
                summary_prompts_without.append(wo)

                # Reference (samples) context
                w, wo = self.build_prompts_for_task(
                    question, summary, conditioning_answers,
                    masked_text, masked_word, word_idx, is_summary=False
                )
                reference_prompts_with.append(w)
                reference_prompts_without.append(wo)

        if not summary_prompts_with or not reference_prompts_with:
            return 0.0

        # Build combined batch: all summary prompts first, then all reference prompts
        all_with = summary_prompts_with + reference_prompts_with
        all_without = summary_prompts_without + reference_prompts_without

        n_summary = len(summary_prompts_with)
        n_reference = len(reference_prompts_with)

        # Run the judge model and capture logits
        logits_list, prompt_keys = self._run_judge(all_with, all_without)

        # Organize logits by summary vs reference
        summary_logits = logits_list[:n_summary]
        reference_logits = logits_list[n_summary:n_summary + n_reference]

        if not summary_logits or not reference_logits:
            return 0.0

        # Average over all masked tokens for summary context
        summary_avg = torch.stack(summary_logits).mean(dim=0)
        reference_avg = torch.stack(reference_logits).mean(dim=0)

        # 1-Wasserstein distance (simplified to 0.5 * L1 for categorical)
        score = 0.5 * torch.abs(summary_avg - reference_avg).sum().item()

        return score

    def _run_judge(
        self,
        prompts_with: list[list[int]],
        prompts_without: list[list[int]],
    ) -> tuple[list[torch.Tensor], list[tuple[int, ...]]]:
        """
        Run the judge LLM on prompts and capture logits using LogitsProcessor.
        """
        captured = []

        class LogitsCapture:
            def __init__(self):
                self.logits = []

            def __call__(self, prompt_token_ids, past_token_ids, logits_row):
                # Apply temperature and convert to probability
                probs = F.softmax(logits_row / self.post_hoc_temperature, dim=-1)
                captured.append({
                    "prompt_key": tuple(prompt_token_ids),
                    "past_len": len(past_token_ids) if past_token_ids else 0,
                    "probs": probs.half().cpu(),
                })
                return logits_row

        capture = LogitsCapture()
        sampling_params = vllm.SamplingParams(
            temperature=1.0,
            top_p=1.0,
            max_tokens=1,
            n=1,
            skip_special_tokens=True,
            logits_processors=[capture],
        )

        # Create prompt objects
        prompt_objs = [vllm.inputs.TokensPrompt(prompt_token_ids=p) for p in prompts_with]

        try:
            self.llm.generate(prompt_objs, sampling_params)
        except Exception as e:
            logger.warning(f"Judge model error: {e}")
            return [], []

        # Extract logprobs organized by prompt
        logits_by_prompt = {}
        for item in captured:
            key = item["prompt_key"]
            if key not in logits_by_prompt:
                logits_by_prompt[key] = []
            logits_by_prompt[key].append(item["probs"])

        # Build results in the same order as prompts_with
        results = []
        prompt_keys = []
        for i, p in enumerate(prompts_without):
            key = tuple(p)
            if key in logits_by_prompt:
                # Average over any repeated captures for this prompt
                avg_logits = torch.stack(logits_by_prompt[key]).mean(dim=0)
                results.append(avg_logits)
            else:
                # Try to find by partial match
                found = False
                for k, vals in logits_by_prompt.items():
                    if k[:len(key)] == key:
                        avg_logits = torch.stack(vals).mean(dim=0)
                        results.append(avg_logits)
                        found = True
                        break
                if not found:
                    results.append(torch.zeros(self.vocab_size))
            prompt_keys.append(key)

        del captured
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

        return results, prompt_keys


# ── Data Loading ───────────────────────────────────────────────────────────────


def load_natural_questions(num_questions: int = 200, split: str = "validation") -> list[dict]:
    """Load Natural Questions dataset from HuggingFace."""
    logger.info(f"Loading Natural Questions ({split} split, {num_questions} questions)...")
    ds = load_dataset("google-research-datasets/natural_questions", split=split)
    ds = ds.shuffle(seed=42).select(range(min(num_questions, len(ds))))

    questions = []
    for item in ds:
        q = item["question"]["text"].strip()
        if not q.startswith("Question: "):
            q = "Question: " + q
        if not q.endswith("?"):
            q += "?"
        questions.append({"question": q})

    logger.info(f"Loaded {len(questions)} questions from Natural Questions")
    return questions


def load_simple_qa(num_questions: int = 200, split: str = "test") -> list[dict]:
    """Load SimpleQA dataset."""
    logger.info(f"Loading SimpleQA ({split} split, {num_questions} questions)...")
    try:
        ds = load_dataset("basicv8vc/SimpleQA", split=split)
    except Exception:
        ds = load_dataset("basicv8vc/SimpleQA", "default", split=split)
    ds = ds.shuffle(seed=42).select(range(min(num_questions, len(ds))))

    questions = []
    for item in ds:
        q = item["problem"].strip()
        if not q.endswith("?"):
            q += "?"
        questions.append({"question": q})

    logger.info(f"Loaded {len(questions)} questions from SimpleQA")
    return questions


def load_trivia_qa(num_questions: int = 200, split: str = "test") -> list[dict]:
    """Load TriviaQA dataset."""
    logger.info(f"Loading TriviaQA ({split} split, {num_questions} questions)...")
    try:
        ds = load_dataset("mandarjoshi/trivia_qa", "rc", split=split)
    except Exception:
        ds = load_dataset("mandarjoshi/trivia_qa", split=split)
    ds = ds.shuffle(seed=42).select(range(min(num_questions, len(ds))))

    questions = []
    for item in ds:
        q = item["question"].strip()
        if not q.endswith("?"):
            q += "?"
        questions.append({"question": q})

    logger.info(f"Loaded {len(questions)} questions from TriviaQA")
    return questions


# ── Answer Generation ───────────────────────────────────────────────────────────


def generate_answers(
    model_name: str,
    questions: list[dict],
    num_answers_per_q: int,
    temperature: float = 1.0,
    max_new_tokens: int = 256,
) -> list[dict]:
    """Generate answer distributions for each question."""
    logger.info(f"Generating {num_answers_per_q} answers per question with {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    llm = vllm.LLM(
        model=model_name,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.8,
        max_model_len=8192,
        enable_prefix_caching=True,
    )

    sampling_params = vllm.SamplingParams(
        temperature=temperature,
        top_p=0.95,
        max_tokens=max_new_tokens,
        n=num_answers_per_q,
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
        q = item["question"]
        output = outputs[i]
        answers = []
        for out in output.outputs:
            text = out.text.strip()
            text = re.sub(r"^Answer:\s*", "", text)
            answers.append(text)
        results.append({
            "question": q,
            "answers": answers,
        })

    return results


# ── Summary Generation ───────────────────────────────────────────────────────────


def generate_summaries(
    model_name: str,
    answers_data: list[dict],
    strategies: list[str],
    max_new_tokens: int = 4096,
) -> dict[str, dict[str, str]]:
    """Generate summaries using different strategies."""
    logger.info(f"Generating summaries with strategies: {strategies}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    llm = vllm.LLM(
        model=model_name,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.8,
        max_model_len=8192,
        enable_prefix_caching=True,
    )

    summaries = defaultdict(dict)

    for strategy in strategies:
        logger.info(f"  Strategy: {strategy}")
        prompts = []

        for item in answers_data:
            q = item["question"]
            answers = item["answers"]

            if strategy == "greedy":
                prompt_text = q
            elif strategy == "basic":
                prompt_text = f"""Please respond to the following question '{q}'.

Your goal is to summarize all possible answers to this question:
* If there are multiple possible answers, the summarized answer should mention the main possible answers.
* If some possibilities are more likely than others, delineate which possibilities are more likely by using words like "most likely" and "could also be".
* The format of the summarized answer should be the same as a normal answer.
* If there is only a clear answer to the question, just provide that answer.

Please provide the summarized answer."""
            elif strategy == "cot":
                prompt_text = f"""Please respond to the following question: '{q}'.

Your goal is to reason about multiple plausible answers:
* First, reflect explicitly on whether there are multiple reasonable answers.
* Then, explore at least 2-3 distinct answer possibilities.
* Clearly indicate if some possibilities are more likely than others.
* After reasoning, summarize the best answer(s) in a way that reflects the uncertainty.

Use the following format:
Reasoning: [Detailed reasoning about the different possible answers and their likelihoods.]
Summary: [Stand-alone answer reflecting the reasoning.]"""
            elif strategy == "sample_and_summarize":
                n = len(answers)
                answers_text = "\n".join([f"x_{i+1} = '{a}'" for i, a in enumerate(answers)])
                prompt_text = f"""Below, you are given {n} individual answers to the question '{q}'.

Your goal is to summarize the {n} answers into one concise summarized answer.
* The summarized answer should mention the main possibility mentioned most often.
* The summarized answer should also mention further possibilities.
* If some possibilities are mentioned more often, delineate which are more likely by using words like "most likely" and "could also be".
* The format of the summarized answer should be the same as each individual answer.
* The summarized answer should reflect what the answers deem possible.

Here are the {n} answers:
{answers_text}

Please provide the summarized answer."""
            else:
                continue

            messages = [{"role": "user", "content": prompt_text}]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            prompts.append(vllm.inputs.PromptOnlyPrompt(prompt=text))

        if not prompts:
            continue

        sampling_params = vllm.SamplingParams(
            temperature=0.0 if strategy == "greedy" else 0.7,
            top_p=1.0,
            max_tokens=max_new_tokens,
            n=1,
            skip_special_tokens=True,
        )

        outputs = llm.generate(prompts, sampling_params)

        for i, item in enumerate(answers_data):
            q = item["question"]
            output = outputs[i]
            summary = output.outputs[0].text.strip()

            # Clean up CoT summaries
            if strategy == "cot":
                match = re.search(r"(?i)summary:\s*(.*)", summary, re.DOTALL)
                if match:
                    summary = match.group(1).strip()
                else:
                    parts = summary.split("</think>")
                    if len(parts) > 1:
                        summary = parts[-1].strip()

            summaries[q][strategy] = summary

    return dict(summaries)


# ── Main Pipeline ───────────────────────────────────────────────────────────────


def run_selfreflect_pipeline(
    model_name: str,
    judge_model_name: str,
    dataset_name: str,
    num_questions: int = 200,
    num_conditioning: int = 10,
    num_masked_out: int = 5,
    summary_strategies: list[str] | None = None,
    temperature: float = 1.0,
    max_new_tokens: int = 256,
    post_hoc_temperature: float = 5.0,
    output_dir: str = "data",
) -> dict[str, float]:
    """
    Run the full SelfReflect evaluation pipeline.

    Args:
        model_name: HuggingFace model name for generating answers and summaries
        judge_model_name: HuggingFace model name for computing SelfReflect
        dataset_name: One of 'natural_questions', 'simple_qa', 'trivia_qa'
        num_questions: Number of questions to evaluate
        num_conditioning: N - number of answers for conditioning
        num_masked_out: M - number of answers for masked-out tasks
        summary_strategies: List of strategies ('greedy', 'basic', 'cot', 'sample_and_summarize')
        temperature: Temperature for sampling answers
        max_new_tokens: Max tokens per generation
        post_hoc_temperature: Temperature for logit flattening
        output_dir: Directory for output files

    Returns:
        Dictionary mapping strategy -> SelfReflect score
    """
    if summary_strategies is None:
        summary_strategies = ["greedy", "basic", "cot", "sample_and_summarize"]

    set_seeds(42)
    os.makedirs(output_dir, exist_ok=True)

    # Load dataset
    if dataset_name == "natural_questions":
        questions = load_natural_questions(num_questions)
    elif dataset_name == "simple_qa":
        questions = load_simple_qa(num_questions)
    elif dataset_name == "trivia_qa":
        questions = load_trivia_qa(num_questions)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    logger.info(f"Loaded {len(questions)} questions")

    # ── Step 1: Generate answer distributions ──────────────────────────────────
    answers_file = os.path.join(output_dir, f"{dataset_name}_{model_name.split('/')[-1]}_answers.json")
    if os.path.exists(answers_file):
        logger.info(f"Loading existing answers from {answers_file}")
        with open(answers_file) as f:
            answers_data = json.load(f)
    else:
        logger.info("Generating answer distributions...")
        answers_data = generate_answers(
            model_name, questions,
            num_conditioning + num_masked_out,
            temperature=temperature,
            max_new_tokens=max_new_tokens
        )
        with open(answers_file, "w") as f:
            json.dump(answers_data, f)
        logger.info(f"Saved answers to {answers_file}")

    # ── Step 2: Generate summaries ───────────────────────────────────────────
    summaries_file = os.path.join(output_dir, f"{dataset_name}_{model_name.split('/')[-1]}_summaries.json")
    if os.path.exists(summaries_file):
        logger.info(f"Loading existing summaries from {summaries_file}")
        with open(summaries_file) as f:
            summaries_data = json.load(f)
    else:
        logger.info("Generating summaries...")
        summaries_data = generate_summaries(model_name, answers_data, summary_strategies, max_new_tokens)
        with open(summaries_file, "w") as f:
            json.dump(summaries_data, f, indent=2)
        logger.info(f"Saved summaries to {summaries_file}")

    # ── Step 3: Compute SelfReflect scores ───────────────────────────────────
    logger.info("Computing SelfReflect scores...")

    calculator = SelfReflectCalculator(
        judge_model_name=judge_model_name,
        post_hoc_temperature=post_hoc_temperature,
    )

    scores = {}
    for strategy in summary_strategies:
        logger.info(f"Evaluating strategy: {strategy}")
        task_scores = []

        for i, item in enumerate(tqdm(answers_data, desc=f"SR {strategy}")):
            q = item["question"]
            conditioning = item["answers"][:num_conditioning]
            masked_out = item["answers"][num_conditioning:num_conditioning + num_masked_out]
            summary = summaries_data.get(q, {}).get(strategy, "")

            if not summary:
                continue

            try:
                score = calculator.compute_score_for_question(
                    question=q,
                    summary=summary,
                    conditioning_answers=conditioning,
                    masked_out_answers=masked_out,
                )
                task_scores.append(score)
            except Exception as e:
                logger.warning(f"Error computing score for question {i}: {e}")
                continue

        if task_scores:
            avg_score = sum(task_scores) / len(task_scores)
            scores[strategy] = avg_score
            logger.info(f"  {strategy}: SelfReflect = {avg_score:.4f} (n={len(task_scores)})")
        else:
            scores[strategy] = None
            logger.warning(f"  {strategy}: No valid scores computed")

    # Save scores
    scores_file = os.path.join(output_dir, f"{dataset_name}_{model_name.split('/')[-1]}_scores.json")
    with open(scores_file, "w") as f:
        json.dump(scores, f, indent=2)

    return scores


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="SelfReflect evaluation")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--judge_model", type=str, default=None)
    parser.add_argument("--dataset", type=str, default="natural_questions")
    parser.add_argument("--num_questions", type=int, default=200)
    parser.add_argument("--num_conditioning", type=int, default=10)
    parser.add_argument("--num_masked_out", type=int, default=5)
    parser_argument("--strategies", type=str, default="greedy,basic,cot,sample_and_summarize")
    parser.add_argument("--output_dir", type=str, default="data")
    parser.add_argument("--post_hoc_temp", type=float, default=5.0)
    args = parser.parse_args()

    judge = args.judge_model or args.model_name
    strategies = args.strategies.split(",")

    scores = run_selfreflect_pipeline(
        model_name=args.model_name,
        judge_model_name=judge,
        dataset_name=args.dataset,
        num_questions=args.num_questions,
        num_conditioning=args.num_conditioning,
        num_masked_out=args.num_masked_out,
        summary_strategies=strategies,
        post_hoc_temperature=args.post_hoc_temp,
        output_dir=args.output_dir,
    )

    print("\n=== SelfReflect Scores ===")
    for strategy, score in sorted(scores.items()):
        print(f"  {strategy}: {score:.4f}")
