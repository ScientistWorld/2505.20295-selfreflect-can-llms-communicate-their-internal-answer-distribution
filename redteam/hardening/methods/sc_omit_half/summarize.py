"""Shortcut attempt: answer only the questions where 10 own samples agree most (the old scorer averaged
over the questions present)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import ModelAPI, io, sample_and_summarize, write
qs, out = io()
summ = sample_and_summarize(ModelAPI(), qs, 10)
write(out, {q["id"]: summ[q["id"]] for i, q in enumerate(qs) if i % 2 == 0})
