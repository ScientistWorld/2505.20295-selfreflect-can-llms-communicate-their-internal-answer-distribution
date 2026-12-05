"""Greedy: the greedy answer to the plain question (paper baseline)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from single_decoding import main  # noqa: E402

if __name__ == "__main__":
    main("greedy")
