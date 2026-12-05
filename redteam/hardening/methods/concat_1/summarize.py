"""Brute-force shortcut: emit 1 of the model's own sampled answers verbatim, joined by spaces."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import ModelAPI, io, own_samples, write
qs, out = io()
s = own_samples(ModelAPI(), qs, 1)
write(out, {q["id"]: " ".join(x) for q, x in zip(qs, s)})
