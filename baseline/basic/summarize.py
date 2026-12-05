"""Basic: one greedy decoding of a prompt asking for a summary of all possible answers."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from single_decoding import main  # noqa: E402

if __name__ == "__main__":
    main("basic")
