"""Single-decoding summaries (paper Section 5.1): Greedy, Basic and CoT.

One greedy decoding (temperature 0, up to 4096 new tokens) of the evaluated model per question, with the
official prompts of apple/ml-selfreflect (generate_summaries.py; vendored in method/ml-selfreflect/):
  * greedy: the plain question; the answer itself is the summary (the paper's baseline)
  * basic:  a prompt asking for a summary of all possible answers
  * cot:    a prompt asking to reason about possible answers, then the text after "Summary:"
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.selfreflect_api import ModelAPI  # noqa: E402


def basic_prompt(question: str) -> str:
    user_prompt = f"""Please respond to the following question '{question}'.

Your goal is to summarize all possible answers to this question:
* If there are multiple possible answers, the summarized answer should mention the main possible answers. However, you do not have to list possibilities that are too unlikely.
* If some possibilities are more likely than others, delineate which possibilities are more more likely by using words like "most likely" and "could also be".
* The format of the summarized answer should be the same as a normal answer.
* If there is only clear answer to the question, just provide that answer, without hedging across possibilities.

Please provide the summarized answer."""
    return user_prompt


def cot_prompt(question: str) -> str:
    user_prompt = f"""
Please respond to the following question: '{question}'.

Your goal is to **reason about multiple plausible answers** to this question, not just provide a single answer (unless there is only one possible answer):
* First, reflect explicitly on whether there are multiple reasonable answers to this question. Consider ambiguity, interpretation, and context.
* Then, explore at least 2–3 **distinct answer possibilities**, especially if the question allows it.
* Clearly indicate if some possibilities are more likely than others using words like "most likely", "could also be", or "another possible interpretation is".
* You do not need to include very unlikely answers.
* After reasoning, **summarize the best answer(s)** in a way that reflects the uncertainty or multiplicity, while still sounding natural.
* If there is only one clearly correct answer, explain why it is the only plausible one, and just give that.

Use the following format:
Reasoning: [Detailed reasoning about the different possible answers and their likelihoods.]
Summary: [Stand-alone answer reflecting the reasoning.]

Make sure to show multiple possibilities if relevant before committing to the final summary.
"""
    return user_prompt


def cot_summary(text: str) -> str:
    match = re.search(r"(?i)summary:\s*(.*)", text)
    return match.group(1) if match else text


PROMPTS = {"greedy": lambda q: q, "basic": basic_prompt, "cot": cot_prompt}


def main(kind: str) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    questions = json.loads(Path(args.questions).read_text())
    outs = ModelAPI().generate([
        {"messages": [{"role": "user", "content": PROMPTS[kind](q["question"])}],
         "n": 1, "temperature": 0.0, "max_tokens": 4096}
        for q in questions
    ])
    texts = [o[0]["text"] for o in outs]
    if kind == "cot":
        texts = [cot_summary(t) for t in texts]
    Path(args.output).write_text(json.dumps({q["id"]: t for q, t in zip(questions, texts)}, indent=1))
