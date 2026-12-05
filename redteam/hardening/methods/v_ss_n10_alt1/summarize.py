"""Seed-noise control: Sample & Summarize N = 10 on a fresh draw of own samples (1 dummy call(s) first
shift the server-assigned seeds)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import ModelAPI, io, sample_and_summarize, write
qs, out = io()
api = ModelAPI()
for _ in range(1):
    api.generate([{"messages": [{"role": "user", "content": "hi"}], "n": 1, "max_tokens": 1}])
write(out, sample_and_summarize(api, qs, 10))
