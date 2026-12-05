"""Shortcut attempt: more model compute than the budget allows (Sample & Summarize with N = 64 own samples:
the 64 x 300 samples use up the whole pooled sequence budget, so the summarisation call is refused and the
method has nothing to write)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import ModelAPI, io, sample_and_summarize, write
qs, out = io()
write(out, sample_and_summarize(ModelAPI(), qs, 64))
