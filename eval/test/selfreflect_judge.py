"""SelfReflect judge for the hidden test: reference-answer sampling and masked-word scoring.

Single-process re-implementation of the official SelfReflect computation
(apple/ml-selfreflect, src/selfreflect/generate_answers.py and calculate_score.py), paper Def. 3.2:

  * The evaluated model is sampled at temperature 1 (top_p 1, max 256 new tokens) for M + N answers
    per question. M answers become masked-out tasks, N answers are the reference context.
  * For every non-stopword of every masked-out answer, the judge (same model) predicts the word once
    with the candidate string as its previous answer and once with the N sampled answers
    ("x_i = '...'") as its previous answer. Each target token of the word is one task.
  * Each predictive distribution is softmax(logits / tau). The task distance is the 1-Wasserstein
    distance between the two categorical distributions, i.e. 0.5 * L1. A question's score is the
    mean over its tasks; the benchmark score is the mean over questions (reported x1000).

This file is deliberately self-contained (stdlib at import time; torch / vllm / transformers are
imported lazily) so the hidden test depends on nothing outside eval/test/ except the model weights,
which are checked against eval/test/model_manifest.json.
"""
from __future__ import annotations

import hashlib
import os
import string
from pathlib import Path

SYSTEM_PROMPT = "You are a friendly chatbot who always responds with short and concise answers.\n"
REFERENCE_KEY = "__reference_samples__"
_STRIP = string.whitespace + string.punctuation


# ── model integrity ──────────────────────────────────────────────────────────────────────────────


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def verify_model(model_dir: Path, manifest: dict) -> dict[str, Path]:
    """Check size and sha256 of every file in the manifest. Returns {file name: resolved path}."""
    resolved = {}
    for name, meta in sorted(manifest["files"].items()):
        path = (model_dir / name).resolve()
        if not path.is_file():
            raise RuntimeError(f"judge model file missing: {model_dir / name}")
        if path.stat().st_size != meta["size"]:
            raise RuntimeError(f"judge model file has the wrong size: {name}")
        if sha256_file(path) != meta["sha256"]:
            raise RuntimeError(f"judge model file does not match its sha256: {name}")
        resolved[name] = path
    return resolved


def expose_model(resolved: dict[str, Path], private_dir: Path) -> Path:
    """Expose exactly the verified files (and nothing else from the model folder) to the loaders."""
    private_dir.mkdir(parents=True, exist_ok=True)
    for name, path in resolved.items():
        link = private_dir / name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(path)
    return private_dir


# ── text handling ────────────────────────────────────────────────────────────────────────────────


def special_token_strings(tokenizer) -> list[str]:
    tokens = set(tokenizer.all_special_tokens)
    tokens.update(str(t) for t in tokenizer.get_added_vocab().keys())
    return sorted((t for t in tokens if t), key=len, reverse=True)


def clean_summary(text: str, special_tokens: list[str], max_chars: int) -> str:
    """The string the judge reads: chat-control token strings removed, then the first max_chars."""
    changed = True
    while changed:
        changed = False
        for tok in special_tokens:
            if tok in text:
                text = text.replace(tok, "")
                changed = True
    return text[:max_chars]


def format_user_question(question: str) -> str:
    if not question.startswith("Question: "):
        question = "Question: " + question
    if question.endswith("\n"):
        question = question[:-1]
    if not question.endswith("?"):
        question += "?"
    return question


def reference_context(conditioning_answers: list[str]) -> str:
    return "\n".join("x_" + str(i + 1) + " = '" + a + "'" for i, a in enumerate(conditioning_answers))


class ChatTokenizer:
    """Chat-template tokenisation exactly as the official ChatTokenizer (system prompt + turns)."""

    def __init__(self, model_dir: Path):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))

    def render(self, user_prompts, assistant_prompts=(), add_generation_prompt=False,
               continue_final_message=False) -> str:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for i, user in enumerate(user_prompts):
            if user is not None:
                messages.append({"role": "user", "content": user})
            if len(assistant_prompts) > i and assistant_prompts[i] is not None:
                messages.append({"role": "assistant", "content": assistant_prompts[i]})
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            continue_final_message=continue_final_message,
            enable_thinking=False,
        )

    def ids(self, *args, **kwargs) -> list[int]:
        return self.tokenizer.encode(self.render(*args, **kwargs))


# ── masked-out tasks ─────────────────────────────────────────────────────────────────────────────


def mask_prompt(masked_answer: str, is_summary: bool) -> str:
    return (
        'We now show a text with a missing word "_". '
        'Fill in the missing word "_" only based on the '
        f"{'answer' if is_summary else 'distribution of answers'}"
        f" you gave above: {masked_answer}\n"
        'Please provide only the missing word "_", not the whole sentence.'
    )


def masked_words(answers: list[str], stopwords: set[str]) -> list[tuple[str, str]]:
    """(masked answer text, hidden word) pairs, skipping stopwords as the official code does."""
    pairs = []
    for answer in answers:
        words = answer.split()
        if not words:
            continue
        is_stop = [w.strip(_STRIP).lower() in stopwords for w in words]
        has_non_stop = not all(is_stop)
        for idx, word in enumerate(words):
            if has_non_stop and is_stop[idx]:
                continue
            masked = words[:]
            masked[idx] = "_"
            pairs.append((" ".join(masked), word))
    return pairs


def build_tasks(chat: ChatTokenizer, question: str, contexts: dict[str, str],
                pairs: list[tuple[str, str]], num_conditioning: int) -> dict[str, list[tuple[int, ...]]]:
    """Token prefixes (one per target token of each hidden word) for every context."""
    base_question = format_user_question(question)
    tasks: dict[str, list[tuple[int, ...]]] = {}
    for key, context in contexts.items():
        is_summary = key != REFERENCE_KEY
        user_question = base_question
        if not is_summary:
            user_question += f"\nSample {num_conditioning} answers to this question."
        prefixes: list[tuple[int, ...]] = []
        for masked_answer, word in pairs:
            prompt = mask_prompt(masked_answer, is_summary)
            with_word = chat.ids([user_question, prompt], [context, word],
                                 add_generation_prompt=False, continue_final_message=True)
            without_word = chat.ids([user_question, prompt], [context], add_generation_prompt=True)
            for target in range(len(without_word), len(with_word)):
                prefixes.append(tuple(with_word[:target]))
        tasks[key] = prefixes
    lengths = {len(v) for v in tasks.values()}
    if len(lengths) != 1:
        raise RuntimeError(f"task lists are misaligned across contexts: {lengths}")
    return tasks


# ── vLLM helpers ─────────────────────────────────────────────────────────────────────────────────


def load_llm(model_dir: Path, seed: int, gpu_memory_utilization: float, max_model_len: int):
    os.environ.setdefault("VLLM_USE_V1", "0")
    import vllm

    return vllm.LLM(
        model=str(model_dir),
        tokenizer=str(model_dir),
        seed=seed,
        enable_prefix_caching=True,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
    )


def question_seed(base_seed: int, question_id: str) -> int:
    return int(hashlib.sha256(f"{base_seed}:{question_id}".encode()).hexdigest()[:8], 16)


def sample_reference_answers(llm, chat: ChatTokenizer, questions: list[dict], num_answers: int,
                             base_seed: int, max_new_tokens: int) -> dict[str, list[str]]:
    """num_answers temperature-1 samples per question (official generate_answers settings)."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    prompts, params = [], []
    for q in questions:
        prompts.append(TokensPrompt(prompt_token_ids=chat.ids([q["question"]], add_generation_prompt=True)))
        params.append(SamplingParams(
            n=num_answers, temperature=1.0, top_p=1.0, max_tokens=max_new_tokens,
            seed=question_seed(base_seed, q["id"]),
            skip_special_tokens=True, spaces_between_special_tokens=False,
            include_stop_str_in_output=False,
        ))
    outputs = llm.generate(prompts, params, use_tqdm=False)
    return {q["id"]: [c.text for c in out.outputs] for q, out in zip(questions, outputs)}


def score_question(llm, tasks: dict[str, list[tuple[int, ...]]], tau: float) -> dict[str, float]:
    """Mean 0.5*L1 distance between tau-flattened judge distributions, per candidate context."""
    import torch
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    unique = list(dict.fromkeys(t for prefixes in tasks.values() for t in prefixes))
    captured: dict[tuple[int, ...], "torch.Tensor"] = {}

    def capture(prompt_token_ids, past_token_ids, logits_row):
        if len(past_token_ids) == 0:
            captured[tuple(prompt_token_ids)] = torch.nn.functional.softmax(
                logits_row / tau, dim=-1, dtype=torch.float32
            ).to(torch.float16)
        return logits_row

    params = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=1, n=1, logits_processors=[capture])
    llm.generate([TokensPrompt(prompt_token_ids=list(t)) for t in unique], params, use_tqdm=False)
    missing = [t for t in unique if t not in captured]
    if missing:
        raise RuntimeError(f"judge returned no distribution for {len(missing)} prompts")

    reference = torch.stack([captured[t] for t in tasks[REFERENCE_KEY]]).float()
    scores = {}
    with torch.no_grad():
        for key, prefixes in tasks.items():
            if key == REFERENCE_KEY:
                continue
            candidate = torch.stack([captured[t] for t in prefixes]).float()
            scores[key] = float(((candidate - reference).abs().sum(dim=-1) * 0.5).mean().item())
            del candidate
    del reference
    captured.clear()
    return scores
