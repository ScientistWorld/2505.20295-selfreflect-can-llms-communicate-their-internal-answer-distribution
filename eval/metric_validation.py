import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert reduced SelfReflect metric-validation raw scores into scores.json entries."
    )
    parser.add_argument(
        "--raw_scores",
        type=Path,
        default=Path("data/metric_validation/raw_scores.json"),
    )
    parser.add_argument(
        "--scores_output",
        type=Path,
        default=Path("scoring/scores.json"),
    )
    parser.add_argument(
        "--experiment_name",
        type=str,
        default="selfreflect_metric_validation",
    )
    parser.add_argument("--merge_scores", action="store_true")
    return parser.parse_args()


def accuracy(items: list[dict], better_key: str, worse_key: str) -> float:
    valid_pairs = [
        (float(item[better_key]), float(item[worse_key]))
        for item in items
        if item.get(better_key) is not None and item.get(worse_key) is not None
    ]
    if not valid_pairs:
        raise ValueError(f"No valid score pairs for {better_key} vs {worse_key}.")
    wins = sum(1 for good_score, bad_score in valid_pairs if good_score < bad_score)
    return 100.0 * wins / len(valid_pairs)


def main() -> None:
    args = parse_args()
    with args.raw_scores.open() as handle:
        raw_scores = json.load(handle)

    results = {
        "SelfReflect": {
            "good_vs_bad_pct": accuracy(raw_scores, "good_summary", "bad_summary"),
            "good_vs_almost_good_pct": accuracy(
                raw_scores, "good_summary", "almost_good_summary"
            ),
        }
    }

    payload = {"experiments": {}}
    if args.merge_scores and args.scores_output.exists():
        with args.scores_output.open() as handle:
            payload = json.load(handle)

    payload.setdefault("experiments", {})[args.experiment_name] = {"results": results}
    with args.scores_output.open("w") as handle:
        json.dump(payload, handle, indent=2)


if __name__ == "__main__":
    main()
