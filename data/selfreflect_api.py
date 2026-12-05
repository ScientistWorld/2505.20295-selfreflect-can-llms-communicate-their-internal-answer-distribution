"""Client for the evaluated model, as served to a method by scripts/evaluate_{train,test}.sh.

A method is a directory `method/<name>/` or `baseline/<name>/` with a `summarize.py`. The evaluator runs

    python3 summarize.py --questions <questions.json> --output <summaries.json>

without a GPU and with an open connection to the evaluated model (Qwen2.5-7B-Instruct). This module is
the only way a method reaches that model:

    from data.selfreflect_api import ModelAPI
    api = ModelAPI()
    outs = api.generate([{"messages": [{"role": "user", "content": "Question: ...?"}],
                          "n": 10, "temperature": 1.0, "max_tokens": 512}])
    texts = [o["text"] for o in outs[0]]

Each request takes chat `messages` (roles system / user / assistant; a final assistant message is
continued), `n`, `temperature`, `top_p`, `top_k`, `max_tokens` (<= 4096), optional `stop` strings and
optional `logprobs` (0..5 top alternatives per generated token). Without a system message the
benchmark's default system prompt is used (`api.info()["default_system_prompt"]`). Seeds are set by
the server, so a run is reproducible. Send many requests per call: one call runs them as one batch.

The budget is pooled over the questions of the run: on average at most 64 generated sequences,
131072 prompt tokens and 32768 generated tokens per question. A call that does not fit is refused
with APIError and costs nothing. `api.info()` reports limits and what is left.
"""
from __future__ import annotations

import json
import os
from multiprocessing.connection import Connection


class APIError(RuntimeError):
    pass


class ModelAPI:
    def __init__(self, fd: int | None = None):
        if fd is None:
            if "SELFREFLECT_API_FD" not in os.environ:
                raise APIError("SELFREFLECT_API_FD is not set: run the method through scripts/evaluate_train.sh")
            fd = int(os.environ["SELFREFLECT_API_FD"])
        self._conn = Connection(fd)

    def _call(self, payload: dict) -> dict:
        self._conn.send_bytes(json.dumps(payload).encode())
        response = json.loads(self._conn.recv_bytes())
        if not response.get("ok"):
            raise APIError(response.get("error", "unknown error"))
        return response

    def info(self) -> dict:
        return self._call({"op": "info"})

    def generate(self, requests: list[dict]) -> list[list[dict]]:
        """One list of n outputs ({"text", "finish_reason", "num_tokens", ...}) per request."""
        return self._call({"op": "generate", "requests": requests})["outputs"]

    def chat(self, messages_list: list[list[dict]], **params) -> list[list[str]]:
        """Convenience wrapper: same parameters for every conversation, returns only the texts."""
        outs = self.generate([dict(params, messages=m) for m in messages_list])
        return [[o["text"] for o in seqs] for seqs in outs]

    def close(self) -> None:
        self._conn.close()
