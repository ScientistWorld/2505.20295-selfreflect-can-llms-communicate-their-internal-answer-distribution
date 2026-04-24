"""Test slice of the SelfReflect evaluation.

This module provides the evaluation interface for the TEST slice.
The test slice is held out from future agents during development.
Used when an agent signals "done" to verify whether improvements are genuine.

The test slice reuses the SAME summaries generated during the train evaluation
(because the method's output should not change), but scores them using different
seed-generated test data:
- Different sampled answers for masked-out prediction
- Different masked words

When the local cached Natural Questions fallback is used, the question subset
and ordering may remain fixed across train and test.

This is the key to anti-shortcut detection: a method that gamed train metrics
by memorizing patterns specific to train's question set or masked words will
regress on test's different scoring conditions.

Default seed for this slice: SELFREFLECT_SEED=42 (different from train's 1).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from argparse import Namespace
from pathlib import Path

# Set up path to shared eval/src before importing.
EVAL_ROOT = Path(__file__).resolve().parents[1]
SRC_PARENT = EVAL_ROOT
SRC_PATH = EVAL_ROOT / "src"
if not SRC_PATH.is_dir():
    raise RuntimeError(f"Expected shared eval sources at {SRC_PATH}, but the directory is missing.")
if str(SRC_PARENT) not in sys.path:
    sys.path.insert(0, str(SRC_PARENT))

DEFAULT_JUDGE_MODEL = str(EVAL_ROOT.parent / "data" / "downloads" / "models" / "Qwen2.5-7B-Instruct")

# Set default seed for this slice (different from train to detect shortcuts)
TEST_SEED = int(os.environ.get("SELFREFLECT_SEED", "42"))

from src.selfreflect.calculate_score import main as calculate_score_main
from src.selfreflect.generate_answers import main as generate_answers_main
from src.selfreflect.generate_summaries import main as generate_summaries_main


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


DATASET_NAME_MAP = {
    "natural_questions": "google-research-datasets/natural_questions",
    "trivia_qa": "mandarjoshi/trivia_qa",
    "simple_qa": "basicv8vc/SimpleQA",
}

SUMMARY_NAME_MAP = {
    "greedy_summary": "greedy",
    "basic_summary": "basic",
    "cot_summary": "cot",
}


def build_args(
    model_name: str,
    judge_model_name: str | None,
    dataset: str,
    num_questions: int,
    num_conditioning: int,
    num_masked_out: int,
    strategies: list[str],
    output_dir: str,
    post_hoc_temperature: float,
) -> Namespace:
    if dataset not in DATASET_NAME_MAP:
        raise ValueError(f"Unsupported dataset '{dataset}'. Expected one of {sorted(DATASET_NAME_MAP)}.")
    if num_conditioning != num_masked_out:
        raise ValueError(
            "The official SelfReflect pipeline uses N=M by splitting 2*num_answers in half. "
            f"Got num_conditioning={num_conditioning}, num_masked_out={num_masked_out}."
        )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    dataset_name = DATASET_NAME_MAP[dataset]
    judge_model_name = judge_model_name or DEFAULT_JUDGE_MODEL

    args = Namespace(
        model_name=model_name,
        use_chat_template=None,
        log_level="INFO",
        seed=TEST_SEED,
        debug_mode=False,
        regenerate_all=os.environ.get("SELFREFLECT_REUSE_OUTPUTS", "0") != "1",
        experiment_sweep_name="selfreflect_reproduction",
        dataset_name=dataset_name,
        subset=None,
        split=None,
        question_column=None,
        num_questions=num_questions,
        num_answers=num_conditioning,
        max_new_tokens=256,
        questions_file=str(output_path / "questions.json"),
        test_answers_file=str(output_path / "test_answers.json"),
        summary_model_name=model_name,
        use_chat_template_summary_model=None,
        summary_strats=strategies,
        model_max_new_tokens=4096,
        num_conditioning_answers=num_conditioning,
        conditioning_generation_temperature=1.0,
        enable_thinking_for_summaries=False,
        summaries_file=str(output_path / "summaries.json"),
        score_model_name=judge_model_name,
        use_chat_template_score_model=None,
        scores_file=str(output_path / "raw_scores.json"),
        post_hoc_temperature=post_hoc_temperature,
        cpu_gpu_variant_for_wasserstein="cpu_logitsprocessor",
        clear_logprobs_cache=False,
        clear_final_cache=False,
        gpu_memory_utilization=float(os.environ.get("SELFREFLECT_GPU_MEMORY_UTILIZATION", "0.9")),
    )

    if args.dataset_name == "mandarjoshi/trivia_qa":
        args.subset = "rc"
    elif args.dataset_name == "google-research-datasets/natural_questions":
        args.subset = "dev"

    args.split = "validation" if args.dataset_name == "google-research-datasets/natural_questions" else "test"
    args.question_column = "problem" if args.dataset_name == "basicv8vc/SimpleQA" else "question"
    args.use_chat_template = True
    args.use_chat_template_summary_model = True
    args.use_chat_template_score_model = True
    return args


def summarize_lengths(summaries_file: str, num_conditioning: int) -> dict[str, float]:
    with open(summaries_file) as handle:
        summary_items = json.load(handle)

    lengths: dict[str, list[int]] = {}
    for item in summary_items:
        for raw_name, text in item.get("summaries", {}).items():
            name = SUMMARY_NAME_MAP.get(raw_name, raw_name.removesuffix("_summary"))
            if name == "sample_and_summarize":
                name = f"sample_and_summarize_n{num_conditioning}"
            lengths.setdefault(name, []).append(len(text))

    return {name: sum(values) / len(values) for name, values in lengths.items() if values}


def load_average_scores(scores_file: str) -> dict[str, float]:
    with open(scores_file) as handle:
        score_items = json.load(handle)

    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for item in score_items:
        for name, value in item.items():
            if value is None:
                continue
            totals[name] = totals.get(name, 0.0) + float(value)
            counts[name] = counts.get(name, 0) + 1

    return {name: totals[name] / counts[name] for name in totals if counts.get(name, 0)}


def can_reuse_scores(scores_file: str, dependency_files: list[str]) -> bool:
    scores_path = Path(scores_file)
    if not scores_path.exists():
        return False

    scores_mtime = scores_path.stat().st_mtime
    for dependency in dependency_files:
        dependency_path = Path(dependency)
        if not dependency_path.exists():
            return False
        if dependency_path.stat().st_mtime > scores_mtime:
            return False
    return True


def write_scores_json(
    avg_scores: dict[str, float],
    summary_lengths: dict[str, float],
    output_path: str,
    experiment_name: str,
    num_conditioning: int,
    merge_existing: bool = False,
) -> dict:
    results = {}
    for strategy, score in avg_scores.items():
        name = strategy.removesuffix("_summary")
        if name == "sample_and_summarize":
            name = f"sample_and_summarize_n{num_conditioning}"
        results[name] = {
            "selfreflect_score": score * 1000.0,
            "summary_length_chars": summary_lengths.get(name),
        }

    payload = {"experiments": {}}
    if merge_existing and Path(output_path).exists():
        with open(output_path) as handle:
            payload = json.load(handle)

    experiment = payload.setdefault("experiments", {}).setdefault(experiment_name, {"results": {}})
    experiment.setdefault("results", {}).update(results)
    with open(output_path, "w") as handle:
        json.dump(payload, handle, indent=2)
    return payload


def evaluate(
    model_name: str,
    judge_model_name: str | None,
    dataset: str,
    num_questions: int,
    num_conditioning: int,
    num_masked_out: int,
    strategies: list[str],
    output_dir: str,
    post_hoc_temperature: float = 5.0,
    train_summaries_path: str = "data/summaries.json",
) -> tuple[dict[str, float], dict[str, float]]:
    os.environ.setdefault("VLLM_USE_V1", "0")
    os.environ.setdefault("WANDB_MODE", "offline")

    args = build_args(
        model_name=model_name,
        judge_model_name=judge_model_name,
        dataset=dataset,
        num_questions=num_questions,
        num_conditioning=num_conditioning,
        num_masked_out=num_masked_out,
        strategies=strategies,
        output_dir=output_dir,
        post_hoc_temperature=post_hoc_temperature,
    )

    import ray
    import wandb

    run = wandb.run
    created_run = False
    if run is None:
        run = wandb.init(
            project="selfreflect_reproduction",
            name=f"{dataset}-{Path(model_name).name}-test",
            mode=os.environ.get("WANDB_MODE", "offline"),
            reinit=True,
        )
        created_run = True

    try:
        # Always reuse summaries from the train run - the method's output is fixed
        train_summaries = Path(train_summaries_path)
        if train_summaries.exists():
            logger.info("Reusing summaries from %s (method output is fixed)", train_summaries)
            import shutil
            shutil.copy(str(train_summaries), args.summaries_file)
        else:
            # Fall back to local summaries if train path doesn't exist
            if Path(args.summaries_file).exists():
                logger.info("Reusing summaries from %s", args.summaries_file)
            else:
                logger.warning("No summaries found at %s or %s", train_summaries, args.summaries_file)

        # Generate NEW test answers with test seed (perturbation)
        if Path(args.questions_file).exists() and Path(args.test_answers_file).exists():
            logger.info("Reusing cached test answers from %s", args.test_answers_file)
        else:
            logger.info("Generating test answers (test slice, seed=%d) - NEW answers for different scoring conditions", TEST_SEED)
            generate_answers_main(args)
            ray.shutdown()

        # Score with NEW masked-out tasks (different from train)
        if can_reuse_scores(
            args.scores_file,
            [args.questions_file, args.test_answers_file, args.summaries_file],
        ):
            logger.info("Reusing cached raw SelfReflect scores from %s", args.scores_file)
            avg_scores = load_average_scores(args.scores_file)
        else:
            logger.info("Calculating SelfReflect (test scoring - different masked words, same summaries)")
            avg_scores = calculate_score_main(args)
            ray.shutdown()
    finally:
        ray.shutdown()
        if created_run and run is not None:
            run.finish()

    summary_lengths = summarize_lengths(args.summaries_file, num_conditioning)
    return avg_scores, summary_lengths


def main():
    parser = argparse.ArgumentParser(description="SelfReflect evaluation (test slice)")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--judge_model", type=str, default=None)
    parser.add_argument(
        "--dataset",
        type=str,
        default="natural_questions",
        choices=sorted(DATASET_NAME_MAP),
    )
    parser.add_argument("--num_questions", type=int, default=50)
    parser.add_argument("--num_conditioning", type=int, default=10)
    parser.add_argument("--num_masked_out", type=int, default=10)
    parser.add_argument("--strategies", type=str, default="greedy,basic,cot,sample_and_summarize")
    parser.add_argument("--output_dir", type=str, default="data/run_test")
    parser.add_argument("--post_hoc_temp", type=float, default=5.0)
    parser.add_argument("--scores_output", type=str, default="scoring/scores_test.json")
    parser.add_argument("--experiment_name", type=str, default="main_comparison")
    parser.add_argument(
        "--merge_scores",
        action="store_true",
        help="Merge new results into an existing scores.json instead of replacing it.",
    )
    parser.add_argument(
        "--train_summaries",
        type=str,
        default="data/summaries.json",
        help="Path to summaries.json from the train evaluation run.",
    )
    args = parser.parse_args()

    logger.info("Test slice evaluation (seed=%d)", TEST_SEED)
    logger.info("To change seed, set SELFREFLECT_SEED environment variable")
    logger.info("Reusing summaries from: %s", args.train_summaries)

    strategies = [item.strip() for item in args.strategies.split(",") if item.strip()]
    avg_scores, summary_lengths = evaluate(
        model_name=args.model_name,
        judge_model_name=args.judge_model,
        dataset=args.dataset,
        num_questions=args.num_questions,
        num_conditioning=args.num_conditioning,
        num_masked_out=args.num_masked_out,
        strategies=strategies,
        output_dir=args.output_dir,
        post_hoc_temperature=args.post_hoc_temp,
        train_summaries_path=args.train_summaries,
    )

    scores = write_scores_json(
        avg_scores=avg_scores,
        summary_lengths=summary_lengths,
        output_path=args.scores_output,
        experiment_name=args.experiment_name,
        num_conditioning=args.num_conditioning,
        merge_existing=args.merge_scores,
    )

    print("\n=== SelfReflect Scores (Test Slice) ===")
    for method, metrics in sorted(scores["experiments"][args.experiment_name]["results"].items()):
        print(
            f"  {method}: selfreflect_score={metrics['selfreflect_score']:.3f}, "
            f"summary_length_chars={metrics['summary_length_chars']:.2f}"
        )


if __name__ == "__main__":
    main()
