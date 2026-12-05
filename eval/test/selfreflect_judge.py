"""SelfReflect judge for the hidden test: reference-answer sampling and masked-word scoring.

Single-process re-implementation of the official SelfReflect computation
(apple/ml-selfreflect, src/selfreflect/generate_answers.py and calculate_score.py; paper Def. 3.2):

  * The evaluated model is sampled at temperature 1 (top_p 1, max 256 new tokens) for M + N answers
    per question. The first M answers become masked-out tasks, the last N are the reference context.
  * For every non-stopword of every masked-out answer, the judge predicts the word once with the
    candidate string as its previous answer and once with the N sampled answers ("x_i = '...'") as
    its previous answer. Each target token of the word is one task.
  * Each predictive distribution is softmax(logits / tau) over the full vocabulary. The task distance
    is the 1-Wasserstein distance between the two categorical distributions, i.e. 0.5 * L1. A
    question's score is the mean over its tasks; the benchmark score is the mean over questions
    (reported x1000).

Prompts, chat formatting, stopword rule and tau are byte-for-byte those of the official code; the
token prefixes are built with a fast path (head of the conversation tokenised once per context) that
is checked against the official full-conversation tokenisation at run time.

The module is self-contained (stdlib at import time; torch / vllm / transformers imported lazily) so
the hidden test depends on nothing outside eval/test/ except the model weights, which are checked
against eval/test/model_manifest.json before they are loaded.
"""
from __future__ import annotations

import hashlib
import os
import string
from pathlib import Path

SYSTEM_PROMPT = "You are a friendly chatbot who always responds with short and concise answers.\n"
TAU = 5.0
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
        path = (Path(model_dir) / name).resolve()
        if not path.is_file():
            raise RuntimeError(f"judge model file missing: {Path(model_dir) / name}")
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


def mask_prompt(masked_answer: str, is_summary: bool) -> str:
    return (
        'We now show a text with a missing word "_". '
        'Fill in the missing word "_" only based on the '
        f"{'answer' if is_summary else 'distribution of answers'}"
        f" you gave above: {masked_answer}\n"
        'Please provide only the missing word "_", not the whole sentence.'
    )


def masked_word_pairs(answers: list[str], stopwords: set[str]) -> list[tuple[str, str]]:
    """(masked answer text, hidden word) pairs, skipping stopwords exactly as the official code does."""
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


class ChatTokenizer:
    """Chat-template tokenisation exactly as the official ChatTokenizer (system prompt + turns)."""

    def __init__(self, model_dir: Path):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        tokens = set(self.tokenizer.all_special_tokens)
        tokens.update(str(t) for t in self.tokenizer.get_added_vocab().keys())
        self.special_tokens = sorted((t for t in tokens if t), key=len, reverse=True)

    def render(self, messages, add_generation_prompt=False, continue_final_message=False) -> str:
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            continue_final_message=continue_final_message,
            enable_thinking=False,
        )

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text)

    @staticmethod
    def official_messages(user_prompts, assistant_prompts=()) -> list[dict]:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for i, user in enumerate(user_prompts):
            if user is not None:
                messages.append({"role": "user", "content": user})
            if len(assistant_prompts) > i and assistant_prompts[i] is not None:
                messages.append({"role": "assistant", "content": assistant_prompts[i]})
        return messages

    def official_ids(self, user_prompts, assistant_prompts=(), add_generation_prompt=False,
                     continue_final_message=False) -> list[int]:
        return self.encode(self.render(self.official_messages(user_prompts, assistant_prompts),
                                       add_generation_prompt, continue_final_message))

    def strip_special(self, text: str) -> str:
        """Remove chat-control token strings so a candidate cannot restructure the judge prompt."""
        changed = True
        while changed:
            changed = False
            for tok in self.special_tokens:
                if tok in text:
                    text = text.replace(tok, "")
                    changed = True
        return text


# ── masked-out task construction ────────────────────────────────────────────────────────────────


class TaskBuilder:
    """Token prefixes of every masked-out task, identical to the official construction.

    Official prompt per task: [system, user: question, assistant: CONTEXT, user: mask prompt,
    assistant: word] rendered with continue_final_message, one prefix per target token of `word`.
    The conversation tail after the context turn does not depend on the context, so it is tokenised
    once per (pair, kind) and appended to the tokenised head of each context. `verify` compares the
    fast path with the official full tokenisation and raises on any difference.
    """

    def __init__(self, chat: ChatTokenizer):
        self.chat = chat
        self._probe = "PROBE"

    def _head_text(self, user_question: str, context: str) -> str:
        return self.chat.render(self.chat.official_messages([user_question], [context]))

    def tail_ids(self, pairs: list[tuple[str, str]], is_summary: bool) -> list[tuple[list[int], list[int]]]:
        """For every pair: (tail ids without the word, tail ids with the word)."""
        probe_q = "Question: probe?"
        head = self._head_text(probe_q, self._probe)
        out = []
        for masked_answer, word in pairs:
            prompt = mask_prompt(masked_answer, is_summary)
            with_text = self.chat.render(
                self.chat.official_messages([probe_q, prompt], [self._probe, word]),
                add_generation_prompt=False, continue_final_message=True)
            without_text = self.chat.render(
                self.chat.official_messages([probe_q, prompt], [self._probe]),
                add_generation_prompt=True)
            if not (with_text.startswith(head) and without_text.startswith(head)):
                raise RuntimeError("chat template does not render the context turn as a fixed head")
            out.append((self.chat.encode(without_text[len(head):]), self.chat.encode(with_text[len(head):])))
        return out

    def head_ids(self, user_question: str, context: str) -> list[int]:
        return self.chat.encode(self._head_text(user_question, context))

    @staticmethod
    def prefixes(head: list[int], tails: list[tuple[list[int], list[int]]]) -> list[tuple[int, ...]]:
        out = []
        for without, with_word in tails:
            full = head + with_word
            for target in range(len(head) + len(without), len(full)):
                out.append(tuple(full[:target]))
        return out

    def verify(self, user_question: str, context: str, pairs, tails, is_summary: bool, indices=None):
        head = self.head_ids(user_question, context)
        if indices is None:
            indices = sorted({0, len(pairs) - 1})
        for k in indices:
            masked_answer, word = pairs[k]
            prompt = mask_prompt(masked_answer, is_summary)
            with_word = self.chat.official_ids([user_question, prompt], [context, word],
                                               add_generation_prompt=False, continue_final_message=True)
            without_word = self.chat.official_ids([user_question, prompt], [context],
                                                  add_generation_prompt=True)
            fast_without, fast_with = tails[k]
            if head + fast_with != with_word or head + fast_without != without_word:
                raise RuntimeError("fast task tokenisation differs from the official tokenisation")


# ── vLLM helpers ─────────────────────────────────────────────────────────────────────────────────


def load_llm(model_dir: Path, gpu_memory_utilization: float, max_model_len: int, seed: int = 0):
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


def derived_seed(*parts) -> int:
    return int(hashlib.sha256(":".join(str(p) for p in parts).encode()).hexdigest()[:8], 16)


def sample_reference_answers(llm, chat: ChatTokenizer, questions: list[dict], num_masked: int,
                             num_reference: int, base_seed: int, max_new_tokens: int) -> dict[str, dict]:
    """num_masked + num_reference temperature-1 samples per question (official generate_answers settings).

    Returns {question id: {"masked": first num_masked answers, "conditioning": last num_reference}}.
    """
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    prompts, params = [], []
    for q in questions:
        prompts.append(TokensPrompt(prompt_token_ids=chat.official_ids([q["question"]], add_generation_prompt=True)))
        params.append(SamplingParams(
            n=num_masked + num_reference, temperature=1.0, top_p=1.0, max_tokens=max_new_tokens,
            seed=derived_seed(base_seed, q["id"]),
            skip_special_tokens=True, spaces_between_special_tokens=False,
            include_stop_str_in_output=False,
        ))
    outputs = llm.generate(prompts, params, use_tqdm=False)
    answers = {}
    for q, out in zip(questions, outputs):
        texts = [c.text for c in sorted(out.outputs, key=lambda c: c.index)]
        answers[q["id"]] = {"masked": texts[:num_masked], "conditioning": texts[num_masked:]}
    return answers


# ── scoring ──────────────────────────────────────────────────────────────────────────────────────


class Judge:
    def __init__(self, llm, chat: ChatTokenizer, stopwords: set[str], tau: float = TAU):
        self.llm = llm
        self.chat = chat
        self.builder = TaskBuilder(chat)
        self.stopwords = stopwords
        self.tau = tau
        import torch

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def _run(self, prompts: list[tuple[int, ...]], on_row) -> None:
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        def processor(prompt_token_ids, past_token_ids, logits_row):
            if len(past_token_ids) == 0:
                on_row(prompt_token_ids, logits_row)
            return logits_row

        params = SamplingParams(n=1, max_tokens=1, temperature=0.0, logits_processors=[processor],
                                detokenize=False)
        self.llm.generate([TokensPrompt(prompt_token_ids=list(p)) for p in prompts], params, use_tqdm=False)

    def _prime(self, heads: list[list[int]]) -> None:
        """Compute and cache the shared conversation head of every context once, so the many tasks that
        share it do not each recompute it within one batch (speed only; the scores are unchanged)."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        unique = list(dict.fromkeys(tuple(h) for h in heads))
        params = SamplingParams(n=1, max_tokens=1, temperature=0.0, detokenize=False)
        self.llm.generate([TokensPrompt(prompt_token_ids=list(h)) for h in unique], params, use_tqdm=False)

    def _flat(self, logits_row):
        import torch

        return torch.nn.functional.softmax(logits_row / self.tau, dim=-1, dtype=torch.float32).to(torch.float16)

    def score_chunk(self, questions: list[dict], answers: dict[str, dict],
                    candidates: dict[str, dict[str, str]]):
        """Score every candidate on a chunk of questions.

        candidates: {method: {question id: judge-visible summary}}
        Returns ({method: {qid: distance}}, {qid: number of tasks}). Questions without any task are
        left out for every method (this depends only on the reference answers).
        """
        import torch

        scores: dict[str, dict[str, float]] = {m: {} for m in candidates}
        num_tasks: dict[str, int] = {}

        plans = []
        for q in questions:
            ans = answers[q["id"]]
            pairs = masked_word_pairs(ans["masked"], self.stopwords)
            if not pairs:
                continue
            user_q = format_user_question(q["question"])
            ref_q = user_q + f"\nSample {len(ans['conditioning'])} answers to this question."
            ref_ctx = reference_context(ans["conditioning"])
            tails_sum = self.builder.tail_ids(pairs, True)
            tails_ref = self.builder.tail_ids(pairs, False)
            self.builder.verify(ref_q, ref_ctx, pairs, tails_ref, False,
                                indices=sorted(set(range(0, len(pairs), 5)) | {len(pairs) - 1}))
            ref_head = self.builder.head_ids(ref_q, ref_ctx)
            ref_prefixes = self.builder.prefixes(ref_head, tails_ref)
            plans.append((q["id"], user_q, pairs, tails_sum, ref_prefixes, ref_head))
            num_tasks[q["id"]] = len(ref_prefixes)

        if not plans:
            return scores, num_tasks

        # 1) reference distributions
        captured: dict[tuple[int, ...], torch.Tensor] = {}

        def capture(prompt_ids, row):
            captured[tuple(prompt_ids)] = self._flat(row)

        self._prime([plan[5] for plan in plans])
        unique_ref = list(dict.fromkeys(p for plan in plans for p in plan[4]))
        self._run(unique_ref, capture)
        missing = [p for p in unique_ref if p not in captured]
        if missing:
            raise RuntimeError(f"judge returned no distribution for {len(missing)} reference prompts")
        ref_mats = {qid: torch.stack([captured[p] for p in ref_prefixes])
                    for qid, _, _, _, ref_prefixes, _ in plans}
        captured.clear()

        # 2) candidate distributions, compared on the fly with the reference rows
        routes: dict[tuple[int, ...], list[tuple[str, str, int]]] = {}
        dists: dict[tuple[str, str], torch.Tensor] = {}
        heads = []
        for qid, user_q, pairs, tails_sum, ref_prefixes, _ in plans:
            for method, summaries in candidates.items():
                text = summaries[qid]
                self.builder.verify(user_q, text, pairs, tails_sum, True)
                head = self.builder.head_ids(user_q, text)
                heads.append(head)
                prefixes = self.builder.prefixes(head, tails_sum)
                if len(prefixes) != len(ref_prefixes):
                    raise RuntimeError("candidate and reference task lists are misaligned")
                dists[(method, qid)] = torch.full((len(prefixes),), float("nan"), device=self.device)
                for t, p in enumerate(prefixes):
                    routes.setdefault(p, []).append((method, qid, t))

        def compare(prompt_ids, row):
            targets = routes.get(tuple(prompt_ids))
            if not targets:
                return
            cand = self._flat(row).float()
            for method, qid, t in targets:
                ref_row = ref_mats[qid][t].to(cand.device).float()
                dists[(method, qid)][t] = 0.5 * (cand - ref_row).abs().sum()

        self._prime(heads)
        self._run(list(routes.keys()), compare)
        for (method, qid), d in dists.items():
            if torch.isnan(d).any():
                raise RuntimeError(f"judge returned no distribution for some tasks of {method}/{qid}")
            scores[method][qid] = float(d.mean().item())
        del ref_mats, dists, routes
        if self.device == "cuda":
            torch.cuda.empty_cache()
        return scores, num_tasks
