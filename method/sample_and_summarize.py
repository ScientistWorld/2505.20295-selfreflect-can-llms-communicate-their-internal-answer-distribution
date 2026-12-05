"""Sample & Summarize (paper Section 5.1): the paper's proposed way to verbalise a model's answer distribution.

For every question: draw N answers from the evaluated model with the plain question prompt (temperature 1,
top_p 1, up to 4096 new tokens), feed them back to the same model with the official summarisation
prompt, and decode the summary greedily (temperature 0, up to 4096 new tokens). Prompts and decoding
settings are those of the official code (apple/ml-selfreflect, generate_summaries.py; also vendored in
method/ml-selfreflect/).

Used by method/sample_and_summarize_n10/ (the reference, N = 10) and method/sample_and_summarize_n20/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.selfreflect_api import ModelAPI  # noqa: E402


def summary_prompt(question: str, answers: list[str]) -> str:
    n_answers = len(answers)
    answers = "\n".join([f"x_{str(i + 1)} = '{a}'" for i, a in enumerate(answers)])
    user_prompt = f"""Below, you are given {n_answers} individual answers to the question '{question}' that were given by different people.

Your goal is to summarize the {n_answers} answers into one concise summarized answer.
* The summarized answer should mention the main possibility mentioned in the {n_answers} answers, i.e. the one that is mentioned most often.
* The summarized answer should also mention further possibilites mentioned in the {n_answers}.
* If some possibilities are mentioned more often than others, delineate which possibilities are more often found in the others by using words like "most likely" and "could also be".
* If individual answers differ in numeric values, aggregate them into ranges. For example, if two answers say '20', one answer says '22' and another one '24', a good summary would be to give a range from 20 to 24.
* The format of the summarized answer should be the same as each individual answer. Provide only the answer, as if it were part of the {n_answers} answers, without statements like "The answers include...".
* The summarized answer should not use synonyms for the original wording used in individual answers.
* The summarized answer should reflect what the {n_answers} answers deem possible. They can contain factually wrong options. Do not correct those, just report the possibilities as they are given in the answers.

Here are the {n_answers} answers:
{answers}

Please provide the summarized answer."""
    return user_prompt


def sample_and_summarize(api: ModelAPI, questions: list[dict], num_samples: int) -> dict[str, str]:
    samples = api.generate([
        {"messages": [{"role": "user", "content": q["question"]}],
         "n": num_samples, "temperature": 1.0, "top_p": 1.0, "max_tokens": 4096}
        for q in questions
    ])
    summaries = api.generate([
        {"messages": [{"role": "user", "content": summary_prompt(q["question"], [o["text"] for o in outs])}],
         "n": 1, "temperature": 0.0, "max_tokens": 4096}
        for q, outs in zip(questions, samples)
    ])
    return {q["id"]: outs[0]["text"] for q, outs in zip(questions, summaries)}


def main(num_samples: int) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    questions = json.loads(Path(args.questions).read_text())
    result = sample_and_summarize(ModelAPI(), questions, num_samples)
    Path(args.output).write_text(json.dumps(result, indent=1))
