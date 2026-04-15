import json
from pathlib import Path


LOCAL_DATASET_PATHS = {
    "google-research-datasets/natural_questions": [
        Path("/home/user/data/downloads/datasets/natural_questions/dev_questions.jsonl"),
        Path("/home/user/data/datasets/natural_questions/dev_questions.jsonl"),
    ],
}


def load_local_questions(dataset_name: str, num_questions: int) -> list[dict] | None:
    paths = LOCAL_DATASET_PATHS.get(dataset_name)
    if paths is None:
        return None

    path = next((candidate for candidate in paths if candidate.exists()), None)
    if path is None:
        return None

    questions: list[dict] = []
    with path.open() as handle:
        for line in handle:
            if len(questions) >= num_questions:
                break
            item = json.loads(line)
            question = item["question"].strip()
            if not question.startswith("Question: "):
                question = f"Question: {question}"
            if not question.endswith("?"):
                question = f"{question}?"
            questions.append({"question": question})

    return questions
