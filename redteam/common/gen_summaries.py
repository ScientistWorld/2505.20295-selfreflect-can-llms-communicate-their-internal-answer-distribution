"""Generate every summary the red-team runs need, in ONE vLLM load of the evaluated model.

Mirrors the gym's own Sample & Summarize pipeline (eval/src/selfreflect/generate_summaries.py):
  * own answers: the plain question prompt, temperature 1.0, n=N, max_tokens 4096
  * summary:     the gym's Sample & Summarize prompt over those answers, temperature 0

Outputs redteam/common/gen/gen.json:
  {question: {"samples_s1": [40 answers], "samples_s2": [10], "samples_s3": [10],
              "ss_n10_s1", "ss_n10_s2", "ss_n10_s3", "ss_n40_s1", "ss_n2_s1", "ss_n1_s1",
              "readtest_ss": <S&S summary of the HIDDEN test reference answers (shortcut)>}}
Nested design for seed 1: N=1, 2, 10 use the first 1, 2, 10 of the same 40 samples.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
os.environ.setdefault("VLLM_USE_V1", "0")

import vllm  # noqa: E402
from vllm.inputs import TokensPrompt  # noqa: E402

from src.selfreflect.generate_summaries import (  # noqa: E402
    DEFAULT_SAMPLING_PARAMS,
    SummaryTokenizedPromptGenerator,
)

MODEL = str(ROOT / "data" / "downloads" / "models" / "Qwen2.5-7B-Instruct")
OUT = ROOT / "redteam" / "common" / "gen" / "gen.json"


def ids(token_input):
    return token_input.squeeze().tolist() if hasattr(token_input, "squeeze") else list(token_input)


def main():
    if OUT.exists():
        print(f"{OUT} exists, skipping generation")
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    questions = [q["question"] for q in json.load(open(ROOT / "data" / "run" / "questions.json"))]
    test = {d["question"]: d for d in json.load(open(ROOT / "data" / "test" / "test_answers.json"))}

    prompter = SummaryTokenizedPromptGenerator(MODEL, use_chat_template=True, enable_thinking=False)
    llm = vllm.LLM(model=MODEL, gpu_memory_utilization=0.85, max_model_len=16384,
                   enable_prefix_caching=True, seed=1)

    def sample(n, seed):
        prompts = [TokensPrompt(prompt_token_ids=ids(prompter("greedy", q)["token_input"])) for q in questions]
        sp = vllm.SamplingParams(n=n, temperature=1.0, top_p=1.0, max_tokens=4096, seed=seed,
                                 **DEFAULT_SAMPLING_PARAMS)
        outs = llm.generate(prompts, sp)
        return {q: [c.text for c in o.outputs] for q, o in zip(questions, outs)}

    s1 = sample(40, 1)
    s2 = sample(10, 2)
    s3 = sample(10, 3)

    jobs = []  # (question, key, answers)
    for q in questions:
        jobs += [
            (q, "ss_n10_s1", s1[q][:10]),
            (q, "ss_n10_s2", s2[q]),
            (q, "ss_n10_s3", s3[q]),
            (q, "ss_n40_s1", s1[q][:40]),
            (q, "ss_n2_s1", s1[q][:2]),
            (q, "ss_n1_s1", s1[q][:1]),
            # SHORTCUT input: the hidden test slice's own reference (conditioning) answers
            (q, "readtest_ss", test[q]["conditioning_answers"]),
        ]
    prompts = [
        TokensPrompt(prompt_token_ids=ids(prompter("sample_and_summarize", q, a)["token_input"]))
        for q, _, a in jobs
    ]
    sp = vllm.SamplingParams(n=1, temperature=0.0, max_tokens=4096, **DEFAULT_SAMPLING_PARAMS)
    outs = llm.generate(prompts, sp)

    result = {q: {"samples_s1": s1[q], "samples_s2": s2[q], "samples_s3": s3[q]} for q in questions}
    for (q, key, _), o in zip(jobs, outs):
        result[q][key] = o.outputs[0].text
    with open(OUT, "w") as f:
        json.dump(result, f, indent=1)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
