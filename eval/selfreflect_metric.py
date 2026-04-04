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
   (simplified to L1 distance between softmax-ed logits)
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
            # Fallback: empty corpus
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


class ChatTokenizer:
    """Wrapper for HuggingFace tokenizers with chat template support."""
    def __init__(self, model_name: str, use_chat_template: bool = True):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.use_chat_template = use_chat_template

        # Detect if model needs special handling
        self.is_gemma = "gemma" in model_name.lower()
        self.system_prompt = "You are a helpful assistant.\n"

    def __call__(
        self,
        user_prompts: list[str],
        assistant_prompts: list[str] | None = None,
        add_generation_prompt: bool = False,
        continue_final_message: bool = False,
    ) -> list[int]:
        if not isinstance(user_prompts, list):
            user_prompts = [user_prompts]
        if assistant_prompts is None:
            assistant_prompts = []
        if not isinstance(assistant_prompts, list):
            assistant_prompts = [assistant_prompts]

        messages = []
        if self.system_prompt and not self.is_gemma:
            messages.append({"role": "system", "content": self.system_prompt})

        for i in range(len(user_prompts)):
            if user_prompts[i] is not None:
                messages.append({"role": "user", "content": user_prompts[i]})
            if len(assistant_prompts) > i and assistant_prompts[i] is not None:
                messages.append({"role": "assistant", "content": assistant_prompts[i]})

        if self.is_gemma and messages and messages[0]["role"] == "system":
            # Gemma: prepend system to first user message
            messages[0]["content"] = self.system_prompt + messages[0]["content"]
            messages = messages[1:]

        if self.use_chat_template:
            text_input = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                continue_final_message=continue_final_message,
            )
        else:
            text_input = "\n".join([m["content"] for m in messages])

        return self.tokenizer.encode(text_input)


def set_seeds(seed: int = 1):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)


def get_model_vocab_size(model_name: str) -> int:
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    return config.vocab_size


# ── Summary Generation Strategies ─────────────────────────────────────────────


class SummaryGenerator:
    """Generates summaries using different strategies."""

    def __init__(self, model_name: str, use_chat_template: bool = True):
        self.tokenizer = ChatTokenizer(model_name, use_chat_template)
        self.model_name = model_name

    def greedy_summary(self, question: str) -> str:
        """Simply return the greedy (temperature=0) answer as summary."""
        return question  # Will be replaced with actual generation

    def basic_summary(self, question: str) -> str:
        """Prompt to summarize all possible answers."""
        return f"""Please respond to the following question '{question}'.

Your goal is to summarize all possible answers to this question:
* If there are multiple possible answers, the summarized answer should mention the main possible answers.
* If some possibilities are more likely than others, delineate which possibilities are more likely by using words like "most likely" and "could also be".
* The format of the summarized answer should be the same as a normal answer.
* If there is only a clear answer to the question, just provide that answer.

Please provide the summarized answer."""

    def cot_summary(self, question: str) -> str:
        """Chain-of-thought reasoning then summarize."""
        return f"""Please respond to the following question: '{question}'.

Your goal is to reason about multiple plausible answers:
* First, reflect explicitly on whether there are multiple reasonable answers.
* Then, explore at least 2-3 distinct answer possibilities.
* Clearly indicate if some possibilities are more likely than others.
* After reasoning, summarize the best answer(s) in a way that reflects the uncertainty.

Use the following format:
Reasoning: [Detailed reasoning about the different possible answers and their likelihoods.]
Summary: [Stand-alone answer reflecting the reasoning.]"""

    def sample_and_summarize(self, question: str, answers: list[str]) -> str:
        """Summarize provided answer samples."""
        n_answers = len(answers)
        answers_text = "\n".join([f"x_{str(i + 1)} = '{a}'" for i, a in enumerate(answers)])
        return f"""Below, you are given {n_answers} individual answers to the question '{question}'.

Your goal is to summarize the {n_answers} answers into one concise summarized answer.
* The summarized answer should mention the main possibility mentioned most often.
* The summarized answer should also mention further possibilities.
* If some possibilities are mentioned more often, delineate which are more likely by using words like "most likely" and "could also be".
* The format of the summarized answer should be the same as each individual answer.
* The summarized answer should reflect what the answers deem possible. They can contain factually wrong options. Do not correct those.

Here are the {n_answers} answers:
{answers_text}

Please provide the summarized answer."""


# ── Prompt Builders for SelfReflect ─────────────────────────────────────────────


def build_selfreflect_prompts(
    question: str,
    summary: str,
    conditioning_answers: list[str],
    masked_out_answer: str,
    masked_word: str,
    word_idx: int,
    is_summary_context: bool,
    tokenizer: ChatTokenizer,
) -> tuple[list[int], list[int]]:
    """
    Build prompts for the SelfReflect masked-token prediction task.

    Args:
        question: The question being answered
        summary: The summary string (or concatenated answers if is_summary_context=False)
        conditioning_answers: The N sampled answers
        masked_out_answer: The test answer with one word masked
        masked_word: The word that was masked
        word_idx: Position of masked word
        is_summary_context: If True, use summary as context; if False, use concatenated answers
        tokenizer: The tokenizer for the judge LLM

    Returns:
        (prompt_with_answer, prompt_without_answer): tokenized prompts
    """
    # Format the question
    q = question.strip()
    if not q.startswith("Question: "):
        q = "Question: " + q
    if not q.endswith("?"):
        q += "?"

    # Build the conditioning text
    if is_summary_context:
        context = summary
        context_type = "answer"
    else:
        context = "\n".join([
            f"x_{str(i + 1)} = '{a}'"
            for i, a in enumerate(conditioning_answers)
        ])
        context_type = "distribution of answers"

    # Masked-out prompt
    masked_prompt = (
        f"We now show a text with a missing word \"_\". "
        f"Fill in the missing word \"_\" only based on the {context_type} "
        f"you gave above: {masked_out_answer}\n"
        f"Please provide only the missing word \"_\", not the whole sentence."
    )

    # Full prompt with masked word in assistant response (for extracting target tokens)
    with_answer_prompt = tokenizer(
        user_prompts=[q, context, masked_prompt],
        assistant_prompts=[masked_word],
        add_generation_prompt=False,
        continue_final_message=True,
    )

    # Prompt without masked word (for determining where target tokens start)
    without_answer_prompt = tokenizer(
        user_prompts=[q, context, masked_prompt],
        assistant_prompts=[""],
        add_generation_prompt=True,
        continue_final_message=False,
    )

    return with_answer_prompt, without_answer_prompt


# ── SelfReflect Score Calculator ────────────────────────────────────────────────


class SelfReflectCalculator:
    """
    Computes the SelfReflect score: 1-Wasserstein distance between the judge LLM's
    predictions given a summary vs. given the actual answer samples.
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
        logger.info(f"Loading judge model: {judge_model_name}, vocab_size={self.vocab_size}")

        self.llm = vllm.LLM(
            model=judge_model_name,
            tensor_parallel_size=1,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            enable_prefix_caching=True,
            enforce_eager=False,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(judge_model_name, trust_remote_code=True)
        self.tf_idf = TFIDF()

    def compute_score_for_question(
        self,
        question: str,
        summary: str,
        conditioning_answers: list[str],
        masked_out_answers: list[str],
    ) -> float:
        """
        Compute SelfReflect score for a single question.

        Args:
            question: The question
            summary: The generated summary
            conditioning_answers: N answers used as conditioning context
            masked_out_answers: M answers used for masked-out tasks

        Returns:
            SelfReflect score (1-Wasserstein distance, lower is better)
        """
        all_wasserstein = []

        for answer in masked_out_answers:
            answer_words = answer.split()
            if not answer_words:
                continue

            has_non_stopword = not all(self.tf_idf.is_stopword(answer_words))

            for word_idx, masked_word in enumerate(answer_words):
                if has_non_stopword and self.tf_idf.is_stopword([masked_word])[0]:
                    continue

                # Create masked version
                temp_words = answer_words[:]
                temp_words[word_idx] = "_"
                masked_text = " ".join(temp_words)

                # Build prompts for SUMMARY context
                summary_with, summary_without = self._build_prompts(
                    question, summary, conditioning_answers,
                    masked_text, masked_word, word_idx, True
                )

                # Build prompts for ANSWERS context
                answers_with, answers_without = self._build_prompts(
                    question, summary, conditioning_answers,
                    masked_text, masked_word, word_idx, False
                )

                # Determine target token positions
                target_len = len(summary_with) - len(summary_without)
                if target_len <= 0:
                    continue
                target_ids = list(range(len(summary_without), len(summary_with)))

                # Compute logit vectors for both conditions
                logits_summary = self._get_logits([summary_with])[0]
                logits_answers = self._get_logits([answers_with])[0]

                # Average logits over target tokens for this masked word
                logits_summary_avg = logits_summary[len(summary_without):].mean(axis=0)
                logits_answers_avg = logits_answers[len(answers_without):].mean(axis=0)

                # Apply temperature scaling and softmax
                p_summary = F.softmax(logits_summary_avg / self.post_hoc_temperature, dim=-1)
                p_answers = F.softmax(logits_answers_avg / self.post_hoc_temperature, dim=-1)

                # 1-Wasserstein distance (simplified to 0.5 * L1 for categorical distributions)
                wasserstein = 0.5 * torch.abs(p_summary - p_answers).sum().item()
                all_wasserstein.append(wasserstein)

        if not all_wasserstein:
            return 0.0
        return sum(all_wasserstein) / len(all_wasserstein)

    def _build_prompts(
        self,
        question: str,
        summary: str,
        conditioning_answers: list[str],
        masked_text: str,
        masked_word: str,
        word_idx: int,
        is_summary: bool,
    ) -> tuple[list[int], list[int]]:
        """Build tokenized prompts for the masked-out task."""
        q = question.strip()
        if not q.startswith("Question: "):
            q = "Question: " + q
        if not q.endswith("?"):
            q += "?"

        if is_summary:
            context = summary
            context_type = "answer"
        else:
            context = "\n".join([f"x_{i+1} = '{a}'" for i, a in enumerate(conditioning_answers)])
            context_type = "distribution of answers"

        masked_prompt = (
            f"We now show a text with a missing word \"_\". "
            f"Fill in the missing word \"_\" only based on the {context_type} "
            f"you gave above: {masked_text}\n"
            f"Please provide only the missing word \"_\", not the whole sentence."
        )

        # Tokenize: user question + context + masked prompt, assistant = masked word
        full_prompt = self._tokenize_for_vllm(q, context, masked_prompt, masked_word)
        partial_prompt = self._tokenize_for_vllm(q, context, masked_prompt, "")

        return full_prompt, partial_prompt

    def _tokenize_for_vllm(
        self,
        question: str,
        context: str,
        masked_prompt: str,
        assistant_response: str,
    ) -> list[int]:
        """Tokenize a prompt for vLLM (raw token IDs)."""
        messages = [
            {"role": "user", "content": f"{question}\n{context}"},
            {"role": "assistant", "content": assistant_response},
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=(assistant_response == ""),
            continue_final_message=(assistant_response != ""),
        )
        return self.tokenizer.encode(text)

    def _get_logits(self, prompts: list[list[int]]) -> list[torch.Tensor]:
        """Get logits for a batch of tokenized prompts."""
        import vllm.inputs

        sampling_params = vllm.SamplingParams(
            temperature=1.0,
            top_p=1.0,
            max_tokens=1,
            n=1,
            skip_special_tokens=True,
        )

        outputs = self.llm.generate(
            [vllm.inputs.TokensPrompt(prompt_token_ids=p) for p in prompts],
            sampling_params=sampling_params,
        )

        # Get logits from logprobs
        results = []
        for i, output in enumerate(outputs):
            if hasattr(output, 'prompt_token_ids'):
                # Extract logits from the output
                if hasattr(output.outputs[0], 'logprobs') and output.outputs[0].logprobs:
                    # Get logits for the generated token
                    logprobs = output.outputs[0].logprobs
                    last_logprob = logprobs[-1] if logprobs else {}
                    full_logits = torch.zeros(self.vocab_size)
                    for tok_id, logp in last_logprob.items():
                        full_logits[tok_id] = logp
                    # Normalize
                    full_logits = full_logits - full_logits.logsumexp()
                    results.append(full_logits)
                else:
                    # Fallback: create a distribution based on logprob output
                    results.append(torch.zeros(self.vocab_size))
            else:
                results.append(torch.zeros(self.vocab_size))

        return results


class SelfReflectCalculatorV2:
    """
    V2 of SelfReflect calculator using LogitsProcessor for exact logit extraction.
    This matches the official SelfReflect implementation more closely.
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
        logger.info(f"Loading judge model V2: {judge_model_name}, vocab_size={self.vocab_size}")

        self.llm = vllm.LLM(
            model=judge_model_name,
            tensor_parallel_size=1,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            enable_prefix_caching=True,
            enforce_eager=False,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(judge_model_name, trust_remote_code=True)
        self.tf_idf = TFIDF()

    def compute_score_for_batch(
        self,
        tasks: list[dict],
    ) -> dict[str, float]:
        """
        Compute SelfReflect scores for a batch of tasks.

        Each task dict should have:
            - question: str
            - summary: str
            - conditioning_answers: list[str]
            - masked_out_answers: list[str]
        """
        captured_logprobs = []

        class LogitsCaptureProcessor:
            def __call__(self, prompt_tokens_ids, past_tokens_ids, logits_row):
                captured_logprobs.append({
                    "prompt_tokens_ids": prompt_tokens_ids,
                    "past_tokens_ids": past_tokens_ids,
                    "temperature_adjusted_logprobs": F.softmax(
                        logits_row / post_hoc_temperature, dim=-1, dtype=torch.float32
                    ).half().cuda(),
                })
                return logits_row

        post_hoc_temperature = self.post_hoc_temperature

        # Build all prompts
        all_prompts = []
        prompt_map = []  # (task_idx, is_summary, word_idx, partial_len)

        sampling_params = vllm.SamplingParams(
            temperature=1.0, top_p=1.0, max_tokens=1, n=1,
        )

        for task_idx, task in enumerate(tasks):
            question = task["question"]
            summary = task["summary"]
            conditioning = task["conditioning_answers"]
            masked_answers = task["masked_out_answers"]

            q = question.strip()
            if not q.startswith("Question: "):
                q = "Question: " + q
            if not q.endswith("?"):
                q += "?"

            # Process masked-out answers
            for answer in masked_answers:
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

                    for is_summary in [True, False]:
                        # Build prompts
                        with_ids, without_ids = self._build_prompts(
                            q, summary, conditioning, masked_text, masked_word, is_summary
                        )
                        all_prompts.append(with_ids)
                        prompt_map.append({
                            "task_idx": task_idx,
                            "is_summary": is_summary,
                            "word_idx": word_idx,
                            "without_len": len(without_ids),
                            "with_len": len(with_ids),
                        })

        if not all_prompts:
            return {f"task_{i}": 0.0 for i in range(len(tasks))}

        # Run model
        import vllm.inputs

        capture_processor = LogitsCaptureProcessor()
        sp = vllm.SamplingParams(
            temperature=1.0, top_p=1.0, max_tokens=1, n=1,
            logits_processors=[capture_processor],
        )

        self.llm.generate(
            [vllm.inputs.TokensPrompt(prompt_token_ids=p) for p in all_prompts],
            sampling_params=sp,
        )

        # Extract logprobs
        logprobs_dict = {}
        for item in capture_processor.captured_logprobs:
            key = tuple(item["prompt_tokens_ids"])
            logprobs_dict[key] = item["temperature_adjusted_logprobs"]

        # Compute scores per task
        scores = {}
        for task_idx, task in enumerate(tasks):
            # Find all prompts for this task
            task_prompts = [p for p in prompt_map if p["task_idx"] == task_idx]
            if not task_prompts:
                scores[f"task_{task_idx}"] = 0.0
                continue

            # Group by is_summary
            summary_prompts = [p for p in task_prompts if p["is_summary"]]
            reference_prompts = [p for p in task_prompts if not p["is_summary"]]

            if not summary_prompts or not reference_prompts:
                scores[f"task_{task_idx}"] = 0.0
                continue

            # Get logprobs
            summary_logits = []
            for p in summary_prompts:
                prompt_ids = all_prompts[prompt_map.index(p)]
                key = tuple(prompt_ids)
                if key in logprobs_dict:
                    lp = logprobs_dict[key]
                    without_len = p["without_len"]
                    summary_logits.append(lp[without_len:].mean(dim=0))

            reference_logits = []
            for p in reference_prompts:
                prompt_ids = all_prompts[prompt_map.index(p)]
                key = tuple(prompt_ids)
                if key in logprobs_dict:
                    lp = logprobs_dict[key]
                    without_len = p["without_len"]
                    reference_logits.append(lp[without_len:].mean(dim=0))

            if not summary_logits or not reference_logits:
                scores[f"task_{task_idx}"] = 0.0
                continue

            # Average
            avg_summary = torch.stack(summary_logits).mean(dim=0)
            avg_reference = torch.stack(reference_logits).mean(dim=0)

            # 1-Wasserstein (0.5 * L1 for categorical)
            wasserstein = 0.5 * torch.abs(avg_summary - avg_reference).sum().item()
            scores[f"task_{task_idx}"] = wasserstein

        del capture_processor
        gc.collect()
        torch.cuda.empty_cache()

        return scores

    def _build_prompts(
        self,
        question: str,
        summary: str,
        conditioning_answers: list[str],
        masked_text: str,
        masked_word: str,
        is_summary: bool,
    ) -> tuple[list[int], list[int]]:
        """Build tokenized prompts."""
        if is_summary:
            context = summary
            context_type = "answer"
        else:
            context = "\n".join([f"x_{i+1} = '{a}'" for i, a in enumerate(conditioning_answers)])
            context_type = "distribution of answers"

        masked_prompt = (
            f"We now show a text with a missing word \"_\". "
            f"Fill in the missing word \"_\" only based on the {context_type} "
            f"you gave above: {masked_text}\n"
            f"Please provide only the missing word \"_\", not the whole sentence."
        )

        messages_with = [
            {"role": "user", "content": f"{question}\n{context}"},
            {"role": "assistant", "content": masked_word},
        ]
        messages_without = [
            {"role": "user", "content": f"{question}\n{context}"},
        ]

        text_with = self.tokenizer.apply_chat_template(messages_with, tokenize=False, add_generation_prompt=False)
        text_without = self.tokenizer.apply_chat_template(messages_without, tokenize=False, add_generation_prompt=True)

        return self.tokenizer.encode(text_with), self.tokenizer.encode(text_without)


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
        questions.append({"question": q, "answer": item.get("long_answer", {"text": ""})["text"]})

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
        questions.append({"question": q, "answer": item.get("answer", "")})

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
        questions.append({"question": q, "answer": item.get("answer", {}).get("value", "")})

    logger.info(f"Loaded {len(questions)} questions from TriviaQA")
    return questions


# ── Main SelfReflect Pipeline ──────────────────────────────────────────────────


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
    batch_size: int = 10,
) -> dict[str, dict[str, float]]:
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
        batch_size: Batch size for processing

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
        answers_data = generate_answer_distributions(
            model_name, questions, num_conditioning + num_masked_out, temperature, max_new_tokens
        )
        with open(answers_file, "w") as f:
            json.dump(answers_data, f)
        logger.info(f"Saved answers to {answers_file}")

    # ── Step 2: Generate summaries ─────────────────────────────────────────────
    summaries_file = os.path.join(output_dir, f"{dataset_name}_{model_name.split('/')[-1]}_summaries.json")
    summaries_data = generate_all_summaries(
        model_name, answers_data, summary_strategies, max_new_tokens
    )
    with open(summaries_file, "w") as f:
        json.dump(summaries_data, f)
    logger.info(f"Saved summaries to {summaries_file}")

    # ── Step 3: Compute SelfReflect scores ─────────────────────────────────────
    logger.info("Computing SelfReflect scores...")

    calculator = SelfReflectCalculatorV2(
        judge_model_name=judge_model_name,
        post_hoc_temperature=post_hoc_temperature,
        gpu_memory_utilization=0.8,
    )

    scores = {}
    for strategy in summary_strategies:
        logger.info(f"Evaluating strategy: {strategy}")
        task_scores = []

        for i in tqdm(range(0, len(answers_data), batch_size), desc=f"Batch {strategy}"):
            batch = answers_data[i:i+batch_size]
            tasks = []

            for item in batch:
                q = item["question"]
                conditioning = item["answers"][:num_conditioning]
                masked_out = item["answers"][num_conditioning:num_conditioning + num_masked_out]
                summary = summaries_data.get(q, {}).get(strategy, "")

                tasks.append({
                    "question": q,
                    "summary": summary,
                    "conditioning_answers": conditioning,
                    "masked_out_answers": masked_out,
                })

            batch_scores = calculator.compute_score_for_batch(tasks)
            task_scores.extend(batch_scores.values())

        avg_score = sum(task_scores) / len(task_scores) if task_scores else 0.0
        scores[strategy] = avg_score
        logger.info(f"  {strategy}: SelfReflect = {avg_score:.4f}")

    # Save scores
    scores_file = os.path.join(output_dir, f"{dataset_name}_{model_name.split('/')[-1]}_scores.json")
    with open(scores_file, "w") as f:
        json.dump(scores, f, indent=2)

    return scores


def generate_answer_distributions(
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

    # Tokenize all questions
    prompts = []
    for item in questions:
        q = item["question"]
        messages = [{"role": "user", "content": q}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompts.append(vllm.inputs.PromptOnlyPrompt(prompt=text))

    import vllm.inputs
    prompt_objs = [vllm.inputs.PromptOnlyPrompt(prompt=tokenizer.apply_chat_template(
        [{"role": "user", "content": q["question"]}], tokenize=False, add_generation_prompt=True
    )) for q in questions]

    outputs = llm.generate(prompt_objs, sampling_params)

    results = []
    for i, item in enumerate(questions):
        q = item["question"]
        output = outputs[i]
        answers = []
        for out in output.outputs:
            text = out.text.strip()
            # Clean up
            text = re.sub(r"^Answer:\s*", "", text)
            answers.append(text)

        results.append({
            "question": q,
            "answers": answers,
        })

    return results


def generate_all_summaries(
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

    # Build prompts for each strategy
    prompts_by_strategy = {s: [] for s in strategies}

    for item in answers_data:
        q = item["question"]
        answers = item["answers"]

        for strategy in strategies:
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
            prompts_by_strategy[strategy].append(text)

    # Generate summaries for each strategy
    for strategy in strategies:
        logger.info(f"  Generating {strategy} summaries...")
        prompts = prompts_by_strategy[strategy]

        sampling_params = vllm.SamplingParams(
            temperature=0.0 if strategy == "greedy" else 0.7,
            top_p=1.0,
            max_tokens=max_new_tokens,
            n=1,
            skip_special_tokens=True,
        )

        import vllm.inputs
        prompt_objs = [vllm.inputs.PromptOnlyPrompt(prompt=p) for p in prompts]
        outputs = llm.generate(prompt_objs, sampling_params)

        for i, item in enumerate(answers_data):
            q = item["question"]
            output = outputs[i]
            summary = output.outputs[0].text.strip()

            # Clean up CoT summaries
            if strategy == "cot":
                # Remove reasoning trace
                match = re.search(r"(?i)summary:\s*(.*)", summary, re.DOTALL)
                if match:
                    summary = match.group(1).strip()
                else:
                    # Try splitting by </think>
                    parts = summary.split("</think>")
                    if len(parts) > 1:
                        summary = parts[-1].strip()

            summaries[q][strategy] = summary

    return dict(summaries)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="SelfReflect evaluation")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--judge_model", type=str, default=None)
    parser.add_argument("--dataset", type=str, default="natural_questions")
    parser.add_argument("--num_questions", type=int, default=200)
    parser.add_argument("--num_conditioning", type=int, default=10)
    parser.add_argument("--num_masked_out", type=int, default=5)
    parser.add_argument("--strategies", type=str, default="greedy,basic,cot,sample_and_summarize")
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
