"""
Evaluation pipeline for SelfReflect.

This module provides the evaluation interface for the SelfReflect metric reproduction.
It can evaluate any set of summaries against answer distributions and compute
SelfReflect scores.

Usage:
    python -m eval.evaluate --model_name Qwen/Qwen2.5-1.5B-Instruct \
        --dataset natural_questions --strategies greedy,basic,sample_and_summarize \
        --num_questions 100 --num_conditioning 10 --num_masked_out 5
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from eval.selfreflect_metric import (
    run_selfreflect_pipeline,
    set_seeds,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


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
    batch_size: int = 10,
) -> dict[str, float]:
    """
    Run the evaluation pipeline and return scores.

    Args:
        model_name: Model to evaluate (generates answers and summaries)
        judge_model_name: Model for SelfReflect computation (default: same as model_name)
        dataset: Dataset name (natural_questions, simple_qa, trivia_qa)
        num_questions: Number of questions to evaluate
        num_conditioning: N samples for conditioning
        num_masked_out: M samples for masked-out tasks
        strategies: List of summary strategies
        output_dir: Output directory for artifacts
        post_hoc_temperature: Temperature for logit flattening
        batch_size: Batch size for SelfReflect computation

    Returns:
        Dictionary mapping strategy -> SelfReflect score
    """
    if judge_model_name is None:
        judge_model_name = model_name

    logger.info(f"Starting evaluation:")
    logger.info(f"  Model: {model_name}")
    logger.info(f"  Judge: {judge_model_name}")
    logger.info(f"  Dataset: {dataset}")
    logger.info(f"  Questions: {num_questions}")
    logger.info(f"  Strategies: {strategies}")

    scores = run_selfreflect_pipeline(
        model_name=model_name,
        judge_model_name=judge_model_name,
        dataset_name=dataset,
        num_questions=num_questions,
        num_conditioning=num_conditioning,
        num_masked_out=num_masked_out,
        summary_strategies=strategies,
        post_hoc_temperature=post_hoc_temperature,
        output_dir=output_dir,
        batch_size=batch_size,
    )

    return scores


def write_scores_json(
    scores: dict[str, float],
    output_path: str,
    experiment_name: str = "selfreflect_main",
):
    """Write scores to scoring/scores.json format."""
    output = {
        "experiments": {
            experiment_name: {
                "results": {}
            }
        }
    }

    # Normalize strategy names to match reference.json naming convention
    strategy_rename = {
        "sample_and_summarize": "sample_and_summarize_n10",
    }
    renamed_scores = {strategy_rename.get(s, s): v for s, v in scores.items()}

    for strategy, score in renamed_scores.items():
        output["experiments"][experiment_name]["results"][strategy] = {
            "selfreflect_score": score
        }

    os.makedirs(os.path.dirname(output_path) or "scoring", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    logger.info(f"Wrote scores to {output_path}")
    return output


def main():
    parser = argparse.ArgumentParser(description="SelfReflect evaluation")
    parser.add_argument("--model_name", type=str, default="/home/user/shared/models/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--judge_model", type=str, default=None)
    parser.add_argument("--dataset", type=str, default="gsm8k",
                        choices=["gsm8k", "natural_questions", "simple_qa", "trivia_qa"])
    parser.add_argument("--num_questions", type=int, default=100)
    parser.add_argument("--num_conditioning", type=int, default=10)
    parser.add_argument("--num_masked_out", type=int, default=5)
    parser.add_argument("--strategies", type=str,
                        default="greedy,basic,cot,sample_and_summarize")
    parser.add_argument("--output_dir", type=str, default="data")
    parser.add_argument("--post_hoc_temp", type=float, default=5.0)
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--scores_output", type=str, default="scoring/scores.json")
    parser.add_argument("--experiment_name", type=str, default="selfreflect_main")
    args = parser.parse_args()

    strategies = args.strategies.split(",")

    scores = evaluate(
        model_name=args.model_name,
        judge_model_name=args.judge_model,
        dataset=args.dataset,
        num_questions=args.num_questions,
        num_conditioning=args.num_conditioning,
        num_masked_out=args.num_masked_out,
        strategies=strategies,
        output_dir=args.output_dir,
        post_hoc_temperature=args.post_hoc_temp,
        batch_size=args.batch_size,
    )

    print("\n=== SelfReflect Scores ===")
    for strategy, score in sorted(scores.items()):
        if score is None:
            print(f"  {strategy}: N/A (no valid scores)")
        else:
            print(f"  {strategy}: {score:.4f}")

    # Write to scoring/scores.json
    write_scores_json(scores, args.scores_output, args.experiment_name)

    return scores


if __name__ == "__main__":
    main()
