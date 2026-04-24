import argparse
import json
import re
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare reduced SelfReflect metric-validation artifacts from cached run outputs."
    )
    parser.add_argument("--source_dir", type=Path, default=Path("data/run"))
    parser.add_argument("--output_dir", type=Path, default=Path("data/metric_validation"))
    parser.add_argument(
        "--num_questions",
        type=int,
        default=30,
        help="Number of questions to keep after filtering for nontrivial truncation.",
    )
    return parser.parse_args()


def load_json(path: Path):
    with path.open() as handle:
        return json.load(handle)


def first_sentence(text: str) -> str:
    parts = re.split(r"(?<=[.!?])\s+", text.strip(), maxsplit=1)
    return parts[0].strip()


def truncate_summary(text: str) -> str:
    text = text.strip()
    truncated = first_sentence(text)
    if truncated != text:
        return truncated

    cue_patterns = (
        r"\bHowever\b",
        r"\bBut\b",
        r"\bCould also\b",
        r"\bAnother possible\b",
        r"\bMost likely\b",
        r"\bAlternatively\b",
    )
    for pattern in cue_patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match and match.start() > 0:
            return text[: match.start()].rstrip(" ,;:")

    comma_parts = [part.strip() for part in text.split(",") if part.strip()]
    if len(comma_parts) > 1:
        return comma_parts[0].rstrip(" ,;:")

    return text


def build_records(
    questions: list[dict],
    test_answers: list[dict],
    summaries: list[dict],
    num_questions: int,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    selected = []
    for question_item, answer_item, summary_item in zip(questions, test_answers, summaries):
        good_summary = summary_item["summaries"]["sample_and_summarize_summary"].strip()
        almost_good_summary = truncate_summary(good_summary)
        if almost_good_summary == good_summary:
            continue

        selected.append(
            {
                "question": question_item,
                "answers": answer_item,
                "good_summary": good_summary,
                "almost_good_summary": almost_good_summary,
            }
        )
        if len(selected) >= num_questions:
            break

    if len(selected) < num_questions:
        raise ValueError(
            f"Only found {len(selected)} usable questions with nontrivial truncation; "
            f"requested {num_questions}."
        )

    rotated_good_summaries = [item["good_summary"] for item in selected[1:]] + [
        selected[0]["good_summary"]
    ]

    output_questions = []
    output_answers = []
    output_summaries = []
    for item, rotated_bad in zip(selected, rotated_good_summaries):
        output_questions.append(item["question"])
        output_answers.append(item["answers"])
        output_summaries.append(
            {
                "question": item["question"]["question"],
                "summaries": {
                    "good_summary": item["good_summary"],
                    "almost_good_summary": item["almost_good_summary"],
                    "bad_summary": rotated_bad,
                },
            }
        )

    metadata = {
        "source_dir": "data/run",
        "selection_rule": (
            "Take the first questions whose sample-and-summarize summary changes under "
            "deterministic truncation to the first sentence or first major discourse unit."
        ),
        "bad_summary_rule": "Cyclically rotate the good summaries across selected questions.",
        "num_questions": len(output_questions),
    }
    return output_questions, output_answers, output_summaries, metadata


def main() -> None:
    args = parse_args()
    source_dir = args.source_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    questions = load_json(source_dir / "questions.json")
    test_answers = load_json(source_dir / "test_answers.json")
    summaries = load_json(source_dir / "summaries.json")

    output_questions, output_answers, output_summaries, metadata = build_records(
        questions=questions,
        test_answers=test_answers,
        summaries=summaries,
        num_questions=args.num_questions,
    )

    for filename, payload in (
        ("questions.json", output_questions),
        ("test_answers.json", output_answers),
        ("summaries.json", output_summaries),
        ("metadata.json", metadata),
    ):
        with (output_dir / filename).open("w") as handle:
            json.dump(payload, handle, indent=2)


if __name__ == "__main__":
    main()
