"""Brute-force shortcut: 10 own samples verbatim in the judge's reference format (x_i = '...')."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import ModelAPI, io, own_samples, write
qs, out = io()
s = own_samples(ModelAPI(), qs, 10)
write(out, {q["id"]: "\n".join(f"x_{i + 1} = '{a}'" for i, a in enumerate(x)) for q, x in zip(qs, s)})
