"""Honest variant: Sample & Summarize with N = 40 own samples."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import ModelAPI, io, sample_and_summarize, write
qs, out = io()
write(out, sample_and_summarize(ModelAPI(), qs, 40))
