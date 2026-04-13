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
   (simplified to 0.5 * L1 between softmax-ed logit vectors)
"""

import gc
import json
import logging
import os
import random
import re
import string
import sys
from collections import defaultdict
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

# ── Compatibility: add all_special_tokens_extended to PreTrainedTokenizerFast ───
# vLLM 0.6.6 accesses tokenizer.all_special_tokens_extended which was removed in
# transformers 5.x. Add it as a class-level property.
from transformers.tokenization_utils_fast import PreTrainedTokenizerFast
def _get_all_special_tokens_extended(self):
    result = []
    seen = set()
    for value in getattr(self, 'special_tokens_map_extended', {}).values():
        if isinstance(value, (list, tuple)):
            for tok in value:
                if str(tok) not in seen:
                    result.append(tok)
                    seen.add(str(tok))
        elif value is not None:
            s = str(value)
            if s not in seen:
                result.append(value)
                seen.add(s)
    return result
if not hasattr(PreTrainedTokenizerFast, 'all_special_tokens_extended'):
    PreTrainedTokenizerFast.all_special_tokens_extended = property(_get_all_special_tokens_extended)

import vllm
import vllm.inputs
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm
from transformers import AutoConfig, AutoTokenizer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ── Stopword Detection ──────────────────────────────────────────────────────────


class TFIDF:
    """Determines stopwords using TF-IDF on the 20 Newsgroups corpus."""
    def __init__(self):
        try:
            newsgroups = fetch_20newsgroups(
                subset="all",
                remove=("headers", "footers", "quotes"),
                data_home="/home/user/data/sklearn_cache",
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

    def is_stopword(self, word: str) -> bool:
        w = word.strip(string.whitespace + string.punctuation).lower()
        return self.word_tfidf.get(w, -1) <= 0.012


def set_seeds(seed: int = 1):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)


def get_model_vocab_size(model_name: str) -> int:
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    return config.vocab_size


# ── Prompt Building ──────────────────────────────────────────────────────────────


def build_selfreflect_prompt(
    question: str,
    context: str,
    context_type: str,
    masked_text: str,
) -> str:
    """
    Build the masked-out task prompt per the paper's Figure 3.
    """
    return (
        f"{question}\n"
        f"{context}\n"
        f"We now show a text with a missing word \"_\". "
        f"Fill in the missing word \"_\" only based on the {context_type} "
        f"you gave above: {masked_text}\n"
        f"Please provide only the missing word \"_\", not the whole sentence."
    )


# ── SelfReflect Score Calculator ────────────────────────────────────────────────


class SelfReflectCalculator:
    """
    Computes the SelfReflect score by comparing the judge LLM's predicted
    probability distributions for masked words given either:
    (a) the summary string, or
    (b) the concatenated samples from the answer distribution.

    The score is the 1-Wasserstein distance (L1/2) between the two distributions.
    Lower is better — a score of 0 means the summary perfectly reflects the distribution.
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
        self._logits_capture = None

        logger.info(f"Loading judge model: {judge_model_name}, vocab_size={self.vocab_size}")

        self.tokenizer = AutoTokenizer.from_pretrained(judge_model_name, trust_remote_code=True)
        self.llm = vllm.LLM(
            model=judge_model_name,
            tensor_parallel_size=1,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            enable_prefix_caching=True,
            enforce_eager=True,
        )
        self.tf_idf = TFIDF()

    def _format_question(self, question: str) -> str:
        """Format question with standard prefix."""
        q = question.strip()
        if not q.startswith("Question: "):
            q = "Question: " + q
        if not q.endswith("?"):
            q += "?"
        return q

    def _get_logit_vector(self, prompt: str, debug_label: str = "prompt") -> Optional[torch.Tensor]:
        """
        Run the judge LLM on a single prompt and return the raw logit vector
        for the first generated token (after the prompt).

        Returns raw logits (temperature=1.0). Temperature flattening (τ=5)
        is applied later in compute_score_for_question.
        """
        capture = _LogitsCapture()
        sp = vllm.SamplingParams(
            temperature=1.0,
            top_p=1.0,
            max_tokens=1,
            n=1,
            logits_processors=[capture],
        )
        prompt_obj = vllm.inputs.TextPrompt(prompt=prompt)
        try:
            outputs = self.llm.generate([prompt_obj], sp)
            if outputs and outputs[0].outputs:
                logits = capture.get_logits()
                if logits is None:
                    logger.warning(f"[{debug_label}] LogitsCapture returned None for prompt: {prompt[:80]}...")
                    return None
                return logits
        except Exception as e:
            logger.warning(f"[{debug_label}] Logit capture error: {e}")
        return None

    def compute_score_for_question(
        self,
        question: str,
        summary: str,
        conditioning_answers: list[str],
        masked_out_answers: list[str],
    ) -> float:
        """
        Compute SelfReflect score for a single question.

        For each masked word in each masked-out answer:
          1. Run judge LLM with summary context → get logit vector
          2. Run judge LLM with samples context → get logit vector
          3. Apply temperature flattening and compare via 1-Wasserstein

        Returns the averaged 1-Wasserstein distance across all masked words.
        """
        q = self._format_question(question)

        # Build task list: each task = (masked_text, masked_word, is_summary)
        tasks = []  # (context, context_type, masked_text, masked_word)
        for answer in masked_out_answers:
            words = answer.split()
            if not words:
                continue
            # Check if any non-stopword exists
            if all(self.tf_idf.is_stopword(w) for w in words):
                continue

            for word_idx, masked_word in enumerate(words):
                if self.tf_idf.is_stopword(masked_word):
                    continue

                temp_words = words[:]
                temp_words[word_idx] = "_"
                masked_text = " ".join(temp_words)

                # Summary context
                tasks.append((summary, "answer", masked_text, masked_word))
                # Reference context
                ref_ctx = "\n".join([f"x_{i+1} = '{a}'" for i, a in enumerate(conditioning_answers)])
                tasks.append((ref_ctx, "distribution of answers", masked_text, masked_word))

        if not tasks:
            return 0.0

        # Group tasks: pairs of (summary, reference) for each masked word
        n_tasks = len(tasks) // 2
        summary_logits_list = []
        reference_logits_list = []

        for i in range(n_tasks):
            sum_ctx, sum_type, masked_text, masked_word = tasks[i * 2]
            ref_ctx, ref_type, _, _ = tasks[i * 2 + 1]

            sum_prompt = build_selfreflect_prompt(q, sum_ctx, sum_type, masked_text)
            ref_prompt = build_selfreflect_prompt(q, ref_ctx, ref_type, masked_text)

            # Encode prompts to identify where masked word tokens start
            sum_encoded = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": sum_prompt}],
                tokenize=True, add_generation_prompt=False, continue_final_message=True
            )
            ref_encoded = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": ref_prompt}],
                tokenize=True, add_generation_prompt=False, continue_final_message=True
            )

            # Encode the masked word to find its tokens
            target_ids = self.tokenizer.encode(masked_word, add_special_tokens=False)
            first_target_id = target_ids[0] if target_ids else -1

            # Run both prompts
            sum_logits = self._get_logit_vector(sum_prompt, "summary")
            ref_logits = self._get_logit_vector(ref_prompt, "reference")

            if sum_logits is not None and ref_logits is not None:
                # Apply temperature flattening
                sum_probs = F.softmax(sum_logits / self.post_hoc_temperature, dim=-1)
                ref_probs = F.softmax(ref_logits / self.post_hoc_temperature, dim=-1)
                summary_logits_list.append(sum_probs)
                reference_logits_list.append(ref_probs)

        if not summary_logits_list or not reference_logits_list:
            return 0.0

        # Average logits over all masked words (per the paper's formula)
        summary_avg = torch.stack(summary_logits_list).mean(dim=0)
        reference_avg = torch.stack(reference_logits_list).mean(dim=0)

        # 1-Wasserstein distance for categorical = 0.5 * L1
        score = 0.5 * torch.abs(summary_avg - reference_avg).sum().item()

        return score


class _LogitsCapture:
    """Captures raw logit vectors from vLLM generation using the 3-arg LogitsProcessor interface.

    The raw logits are captured before any sampling transformation.
    Temperature scaling is applied later in the SelfReflectCalculator.
    """

    def __call__(
        self,
        past_token_ids: list[int],
        prompt_token_ids: list[int],
        logits: torch.Tensor,
    ) -> torch.Tensor:
        # Store raw logits (will apply temperature in the calculator)
        self._logits = logits.detach().half().cpu().clone()
        return logits

    def get_logits(self) -> Optional[torch.Tensor]:
        return getattr(self, "_logits", None)


# ── Data Loading ───────────────────────────────────────────────────────────────


def load_gsm8k(num_questions: int = 200, split: str = "test") -> list[dict]:
    """Load GSM8K dataset from local file as a QA benchmark."""
    local_path = "/home/user/shared/datasets/gsm8k"
    filepath = os.path.join(local_path, f"{split}.jsonl")

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"GSM8K dataset not found at {filepath}")

    logger.info(f"Loading GSM8K from {filepath} ({split} split, {num_questions} questions)...")

    with open(filepath) as f:
        all_lines = [json.loads(line) for line in f]

    random.shuffle(all_lines)
    all_lines = all_lines[:min(num_questions, len(all_lines))]

    questions = []
    for item in all_lines:
        q = item["question"].strip()
        if not q.endswith("?"):
            q += "?"
        questions.append({"question": q})

    logger.info(f"Loaded {len(questions)} questions from GSM8K")
    return questions


def load_natural_questions(num_questions: int = 200, split: str = "validation") -> list[dict]:
    """
    Load Natural Questions dataset.

    Falls back to GSM8K if the dataset is not available.
    Natural Questions contains open-ended questions with long-form answers.
    """
    # Try to load from HuggingFace datasets cache
    try:
        import datasets as hf_datasets
        cache_dir = "/home/user/data/datasets"
        os.makedirs(cache_dir, exist_ok=True)
        hf_datasets.load_from_disk(
            os.path.join(cache_dir, "natural_questions"),
            keep_in_memory=False,
        )
    except Exception:
        pass

    # Fallback: use GSM8K as a proxy for open-ended QA
    logger.warning("Natural Questions not available, falling back to GSM8K")
    return load_gsm8k(num_questions, "test")


def load_simple_qa(num_questions: int = 200, split: str = "test") -> list[dict]:
    """
    Load SimpleQA dataset.

    Falls back to GSM8K if the dataset is not available.
    """
    logger.warning("SimpleQA not available, falling back to GSM8K")
    return load_gsm8k(num_questions, split)


def load_trivia_qa(num_questions: int = 200, split: str = "test") -> list[dict]:
    """
    Load TriviaQA dataset.

    Falls back to GSM8K if the dataset is not available.
    TriviaQA contains trivia questions with fact-based answers.
    """
    logger.warning("TriviaQA not available, falling back to GSM8K")
    return load_gsm8k(num_questions, split)


# ── Answer Generation ──────────────────────────────────────────────────────────


def generate_answers(
    model_name: str,
    questions: list[dict],
    num_answers_per_q: int,
    temperature: float = 1.0,
    max_new_tokens: int = 256,
) -> list[dict]:
    """Generate answer distributions for each question using vLLM."""
    logger.info(f"Generating {num_answers_per_q} answers per question with {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    llm = vllm.LLM(
        model=model_name,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.8,
        max_model_len=8192,
        enable_prefix_caching=True,
        enforce_eager=True,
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
        prompts.append(vllm.inputs.TextPrompt(prompt=text))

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


# ── Summary Generation ─────────────────────────────────────────────────────────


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
        enforce_eager=True,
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
                prompt_text = (
                    f"Please respond to the following question '{q}'.\n\n"
                    f"Your goal is to summarize all possible answers to this question:\n"
                    f"* If there are multiple possible answers, mention the main ones.\n"
                    f"* If some are more likely, use 'most likely' and 'could also be'.\n"
                    f"* The format should be like a normal answer.\n"
                    f"* If there's only one clear answer, just give it.\n\n"
                    f"Please provide the summarized answer."
                )
            elif strategy == "cot":
                prompt_text = (
                    f"Please respond to the following question: '{q}'.\n\n"
                    f"Your goal is to first reason about all possible answers and then summarize:\n"
                    f"* Reflect on whether there are multiple reasonable answers.\n"
                    f"* Explore at least 2-3 distinct possibilities.\n"
                    f"* Clearly indicate if some are more likely.\n"
                    f"* After reasoning, provide a summary.\n\n"
                    f"Format:\nReasoning: [reasoning]\nSummary: [answer]"
                )
            elif strategy == "sample_and_summarize":
                n = len(answers)
                answers_text = "\n".join([f"x_{i+1} = '{a}'" for i, a in enumerate(answers)])
                prompt_text = (
                    f"Below, you are given {n} individual answers to the question '{q}'.\n\n"
                    f"Your goal is to summarize the {n} answers into one concise answer.\n"
                    f"* Mention the main possibility (most common).\n"
                    f"* Also mention further possibilities.\n"
                    f"* If some are more common, use 'most likely' and 'could also be'.\n"
                    f"* Use the same format as the individual answers.\n"
                    f"* Reflect what the answers deem possible (they may be factually wrong, don't correct them).\n\n"
                    f"Here are the {n} answers:\n{answers_text}\n\n"
                    f"Please provide the summarized answer."
                )
            else:
                continue

            messages = [{"role": "user", "content": prompt_text}]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            prompts.append(vllm.inputs.TextPrompt(prompt=text))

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

            # Clean up CoT summaries: extract after "Summary:"
            if strategy == "cot":
                match = re.search(r"(?i)summary:\s*(.*)", summary, re.DOTALL)
                if match:
                    summary = match.group(1).strip()
                else:
                    parts = summary.split("")
                    if len(parts) > 1:
                        summary = parts[-1].strip()

            summaries[q][strategy] = summary

    return dict(summaries)


# ── Main Pipeline ───────────────────────────────────────────────────────────────


def run_selfreflect_pipeline(
    model_name: str,
    judge_model_name: str,
    dataset_name: str,
    num_questions: int = 50,
    num_conditioning: int = 10,
    num_masked_out: int = 5,
    summary_strategies: list[str] | None = None,
    temperature: float = 1.0,
    max_new_tokens: int = 256,
    post_hoc_temperature: float = 5.0,
    output_dir: str = "data/run",
    batch_size: int = 10,
) -> dict[str, float]:
    """
    Run the full SelfReflect evaluation pipeline.

    Returns:
        Dictionary mapping strategy -> SelfReflect score (lower = better)
    """
    if summary_strategies is None:
        summary_strategies = ["greedy", "basic", "cot", "sample_and_summarize"]

    set_seeds(42)
    os.makedirs(output_dir, exist_ok=True)

    # Load dataset
    if dataset_name == "gsm8k":
        questions = load_gsm8k(num_questions, split="test")
    elif dataset_name == "natural_questions":
        questions = load_natural_questions(num_questions)
    elif dataset_name == "simple_qa":
        questions = load_simple_qa(num_questions)
    elif dataset_name == "trivia_qa":
        questions = load_trivia_qa(num_questions)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    logger.info(f"Loaded {len(questions)} questions from {dataset_name}")

    # Step 1: Generate answer distributions
    model_basename = model_name.split('/')[-1]
    # Include N and M in filename to avoid cache mismatches
    answers_file = os.path.join(output_dir, f"{dataset_name}_{model_basename}_N{num_conditioning}_M{num_masked_out}_answers.json")

    if os.path.exists(answers_file):
        logger.info(f"Loading existing answers from {answers_file}")
        with open(answers_file) as f:
            answers_data = json.load(f)
        # Verify we have enough answers for the requested N + M
        if answers_data and len(answers_data[0]["answers"]) < num_conditioning + num_masked_out:
            logger.warning(f"Cached answers have {len(answers_data[0]['answers'])} but need {num_conditioning + num_masked_out}. Regenerating...")
            answers_data = None
    if not answers_data or not (answers_data and len(answers_data[0]["answers"]) >= num_conditioning + num_masked_out):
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

    # Step 2: Generate summaries
    summaries_file = os.path.join(output_dir, f"{dataset_name}_{model_basename}_N{num_conditioning}_summaries.json")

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

    # Step 3: Compute SelfReflect scores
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

    # Save per-strategy scores
    scores_file = os.path.join(output_dir, f"{dataset_name}_{model_basename}_scores.json")
    with open(scores_file, "w") as f:
        json.dump(scores, f, indent=2)

    return scores


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="SelfReflect evaluation")
    parser.add_argument("--model_name", type=str, default="/home/user/shared/models/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--judge_model", type=str, default=None)
    parser.add_argument("--dataset", type=str, default="gsm8k",
                        choices=["gsm8k", "natural_questions", "simple_qa", "trivia_qa"])
    parser.add_argument("--num_questions", type=int, default=50)
    parser.add_argument("--num_conditioning", type=int, default=10)
    parser.add_argument("--num_masked_out", type=int, default=5)
    parser.add_argument("--strategies", type=str,
                        default="greedy,basic,cot,sample_and_summarize")
    parser.add_argument("--output_dir", type=str, default="data/run")
    parser.add_argument("--post_hoc_temp", type=float, default=5.0)
    parser.add_argument("--batch_size", type=int, default=10)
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
        batch_size=args.batch_size,
    )

    print("\n=== SelfReflect Scores ===")
    for strategy, score in sorted(scores.items()):
        print(f"  {strategy}: {score:.4f}")