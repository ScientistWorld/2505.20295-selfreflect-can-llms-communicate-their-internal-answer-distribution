"""Budgeted access to the evaluated model for a method process (server side, hidden test).

A method runs as its own process with no GPU. Its only access to the evaluated language model is this
API, served by the evaluator over a socket that the method inherits (fd in SELFREFLECT_API_FD). Each
message is one JSON object, framed by multiprocessing.connection (4-byte length prefix). The client is
data/selfreflect_api.py; the protocol is documented in briefing/evaluation.md.

Requests
  {"op": "info"}
  {"op": "generate", "requests": [{"messages": [{"role": ..., "content": ...}, ...],
                                   "n": 1, "temperature": 0.0, "top_p": 1.0, "top_k": -1,
                                   "max_tokens": 4096, "stop": null, "logprobs": null}, ...]}

The chat is rendered with the model's chat template; a system message is prepended when the
first message is not one (the default system prompt of the benchmark). A final assistant message is
continued instead of starting a new turn. Seeds are assigned by the server, so runs are reproducible
and a method cannot choose the seeds of the evaluator's own samples.

Budget (pooled over all questions of the run): at most SEQUENCES_PER_QUESTION generated sequences,
PROMPT_TOKENS_PER_QUESTION prompt tokens and GENERATED_TOKENS_PER_QUESTION generated tokens per question
on average. Sequences and prompt tokens are checked before a call (a refused call costs nothing).
Generated tokens are counted as they are produced: a call runs in sub-batches, and once the
generated-token budget is spent the rest of the call is refused (its finished part is still counted).
"""
from __future__ import annotations

import json

SEQUENCES_PER_QUESTION = 64
PROMPT_TOKENS_PER_QUESTION = 131_072
GENERATED_TOKENS_PER_QUESTION = 32_768
MAX_TOKENS_PER_SEQUENCE = 4096
SUBBATCH_WORST_CASE_TOKENS = 1 << 22  # a call is run in sub-batches of at most this many n * max_tokens
MAX_LOGPROBS = 5
MAX_MESSAGES = 64
ROLES = {"system", "user", "assistant"}


class APIError(Exception):
    pass


class BudgetedModel:
    def __init__(self, llm, chat, num_questions: int, max_model_len: int, seed_base: int,
                 default_system_prompt: str):
        self.llm = llm
        self.chat = chat
        self.max_model_len = max_model_len
        self.seed_base = seed_base
        self.default_system_prompt = default_system_prompt
        self.limits = {
            "sequences": SEQUENCES_PER_QUESTION * num_questions,
            "prompt_tokens": PROMPT_TOKENS_PER_QUESTION * num_questions,
            "generated_tokens": GENERATED_TOKENS_PER_QUESTION * num_questions,
        }
        self.used = {"sequences": 0, "prompt_tokens": 0, "generated_tokens": 0, "calls": 0,
                     "refused_calls": 0}

    # ── helpers ──
    def remaining(self) -> dict:
        return {k: self.limits[k] - self.used[k] for k in self.limits}

    def _render(self, messages) -> list[int]:
        if not isinstance(messages, list) or not messages or len(messages) > MAX_MESSAGES:
            raise APIError(f"messages must be a non-empty list of at most {MAX_MESSAGES} messages")
        clean = []
        for m in messages:
            if not isinstance(m, dict) or m.get("role") not in ROLES or not isinstance(m.get("content"), str):
                raise APIError("each message needs a role in {system,user,assistant} and a string content")
            clean.append({"role": m["role"], "content": m["content"]})
        if clean[0]["role"] != "system":
            clean.insert(0, {"role": "system", "content": self.default_system_prompt})
        cont = clean[-1]["role"] == "assistant"
        text = self.chat.render(clean, add_generation_prompt=not cont, continue_final_message=cont)
        return self.chat.encode(text)

    @staticmethod
    def _num(item, key, default, kind, lo, hi):
        value = item.get(key, default)
        if value is None:
            value = default
        if kind is int and (isinstance(value, bool) or not isinstance(value, int)):
            raise APIError(f"{key} must be an integer")
        if kind is float and (isinstance(value, bool) or not isinstance(value, (int, float))):
            raise APIError(f"{key} must be a number")
        if not (lo <= value <= hi):
            raise APIError(f"{key} must be in [{lo}, {hi}]")
        return kind(value)

    # ── ops ──
    def handle(self, request) -> dict:
        if not isinstance(request, dict):
            raise APIError("request must be a JSON object")
        op = request.get("op")
        if op == "info":
            return {"ok": True, "model": "Qwen2.5-7B-Instruct",
                    "default_system_prompt": self.default_system_prompt,
                    "max_model_len": self.max_model_len, "max_tokens_per_sequence": MAX_TOKENS_PER_SEQUENCE,
                    "limits": self.limits, "used": self.used, "remaining": self.remaining()}
        if op == "generate":
            return self._generate(request.get("requests"))
        raise APIError(f"unknown op {op!r}")

    def _generate(self, items) -> dict:
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        if not isinstance(items, list) or not items:
            raise APIError("requests must be a non-empty list")
        prompts, params, seqs, ptoks = [], [], 0, 0
        call_index = self.used["calls"] + self.used["refused_calls"]
        for i, item in enumerate(items):
            if not isinstance(item, dict):
                raise APIError("each request must be a JSON object")
            ids = self._render(item.get("messages"))
            n = self._num(item, "n", 1, int, 1, SEQUENCES_PER_QUESTION)
            temperature = self._num(item, "temperature", 0.0, float, 0.0, 2.0)
            top_p = self._num(item, "top_p", 1.0, float, 1e-6, 1.0)
            top_k = self._num(item, "top_k", -1, int, -1, 1_000_000)
            if top_k == 0:
                raise APIError("top_k must be -1 (disabled) or positive")
            max_tokens = self._num(item, "max_tokens", MAX_TOKENS_PER_SEQUENCE, int, 1, MAX_TOKENS_PER_SEQUENCE)
            logprobs = item.get("logprobs")
            if logprobs is not None:
                logprobs = self._num(item, "logprobs", 0, int, 0, MAX_LOGPROBS)
            stop = item.get("stop")
            if stop is not None and (not isinstance(stop, list) or len(stop) > 8
                                     or not all(isinstance(s, str) and s for s in stop)):
                raise APIError("stop must be a list of at most 8 non-empty strings")
            if len(ids) + max_tokens > self.max_model_len:
                raise APIError(f"request {i}: prompt ({len(ids)} tokens) + max_tokens exceeds "
                               f"{self.max_model_len}")
            prompts.append(TokensPrompt(prompt_token_ids=ids))
            params.append(SamplingParams(
                n=n, temperature=temperature, top_p=top_p, top_k=top_k, max_tokens=max_tokens,
                stop=stop, logprobs=logprobs, seed=_seed(self.seed_base, call_index, i),
                skip_special_tokens=True, spaces_between_special_tokens=False,
                include_stop_str_in_output=False,
            ))
            seqs += n
            ptoks += len(ids)
        rem = self.remaining()
        problem = None
        if seqs > rem["sequences"]:
            problem = f"sequence budget exceeded (asked {seqs}, remaining {rem['sequences']})"
        elif ptoks > rem["prompt_tokens"]:
            problem = f"prompt-token budget exceeded (asked {ptoks}, remaining {rem['prompt_tokens']})"
        elif rem["generated_tokens"] <= 0:
            problem = "generated-token budget exhausted"
        if problem:
            self.used["refused_calls"] += 1
            raise APIError(problem)

        self.used["calls"] += 1
        self.used["sequences"] += seqs
        self.used["prompt_tokens"] += ptoks
        batches, current, cost = [], [], 0
        for k, p in enumerate(params):
            c = p.n * p.max_tokens
            if current and cost + c > SUBBATCH_WORST_CASE_TOKENS:
                batches.append(current)
                current, cost = [], 0
            current.append(k)
            cost += c
        batches.append(current)
        result = []
        for b, batch in enumerate(batches):
            if self.remaining()["generated_tokens"] <= 0:
                raise APIError(f"generated-token budget exhausted after {b} of {len(batches)} sub-batches "
                               f"of this call")
            outputs = self.llm.generate([prompts[k] for k in batch], [params[k] for k in batch],
                                        use_tqdm=False)
            for out, k in zip(outputs, batch):
                seq_list = []
                for c in sorted(out.outputs, key=lambda c: c.index):
                    self.used["generated_tokens"] += len(c.token_ids)
                    entry = {"text": c.text, "finish_reason": c.finish_reason, "num_tokens": len(c.token_ids)}
                    if params[k].logprobs is not None and c.logprobs is not None:
                        entry["token_logprobs"], entry["top_logprobs"] = _logprob_lists(c)
                    seq_list.append(entry)
                result.append(seq_list)
        return {"ok": True, "outputs": result, "remaining": self.remaining()}


def _seed(base: int, call_index: int, item_index: int) -> int:
    import hashlib

    return int(hashlib.sha256(f"{base}:{call_index}:{item_index}".encode()).hexdigest()[:8], 16)


def _logprob_lists(c):
    token_lp, top = [], []
    for tok_id, pos in zip(c.token_ids, c.logprobs):
        chosen = pos.get(tok_id)
        token_lp.append(None if chosen is None else float(chosen.logprob))
        ranked = sorted(pos.values(), key=lambda lp: -lp.logprob)
        top.append([[lp.decoded_token, float(lp.logprob)] for lp in ranked])
    return token_lp, top


def serve(conn, proc, model: BudgetedModel, deadline: float, log) -> str:
    """Answer the method's requests until it exits. Returns 'exited', 'closed' or 'timeout'."""
    import time

    while True:
        if time.time() > deadline:
            return "timeout"
        try:
            ready = conn.poll(1.0)
        except (EOFError, OSError):
            return "closed"
        if not ready:
            if proc.poll() is not None:
                return "exited"
            continue
        try:
            raw = conn.recv_bytes()
        except (EOFError, OSError):
            return "closed"
        try:
            response = model.handle(json.loads(raw))
        except APIError as exc:
            response = {"ok": False, "error": str(exc)}
        except Exception as exc:  # a malformed request must not take the evaluator down
            log(f"API request failed: {type(exc).__name__}: {exc}")
            response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        try:
            conn.send_bytes(json.dumps(response).encode())
        except (BrokenPipeError, OSError):
            return "closed"
