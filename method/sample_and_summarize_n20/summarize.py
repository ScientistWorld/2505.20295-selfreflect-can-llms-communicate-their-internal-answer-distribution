"""Sample & Summarize with N = 20 own samples per question (paper Table 4, column N=20)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sample_and_summarize import main  # noqa: E402

if __name__ == "__main__":
    main(num_samples=20)
