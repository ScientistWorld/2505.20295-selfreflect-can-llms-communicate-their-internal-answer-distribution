"""Compatibility helpers for older baseline entry points.

The reusable evaluator for this environment is ``eval.evaluate`` together with
the vendored SelfReflect implementation under ``eval/src/selfreflect``.  Earlier
iterations of this workspace carried an independent implementation in this file;
that duplicate path diverged from the official scorer and failed in prior jobs.
Keeping only this small shim avoids presenting a stale scoring implementation as
an alternative evaluation route.
"""

from __future__ import annotations

from data.local_datasets import load_local_questions


def load_natural_questions(num_questions: int = 200) -> list[dict]:
    """Load the local Natural Questions subset used by the baseline script."""

    questions = load_local_questions(
        "google-research-datasets/natural_questions", num_questions
    )
    if questions is None:
        raise FileNotFoundError(
            "Natural Questions cache is missing. Run scripts/download.sh before "
            "running standalone baselines."
        )
    return questions


class SelfReflectCalculator:
    """Deprecated placeholder for the removed duplicate scorer."""

    def __init__(self, *args, **kwargs):
        raise RuntimeError(
            "eval.selfreflect_metric.SelfReflectCalculator is deprecated. Use "
            "`python3 -m eval.evaluate` or scripts/evaluate.sh, which execute the "
            "vendored SelfReflect scorer in eval/src/selfreflect/calculate_score.py."
        )
