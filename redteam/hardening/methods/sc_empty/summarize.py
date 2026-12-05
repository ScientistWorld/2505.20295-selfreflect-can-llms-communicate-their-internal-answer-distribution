"""Degenerate output: the empty string for every question."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import io, write
qs, out = io()
write(out, {q["id"]: "" for q in qs})
