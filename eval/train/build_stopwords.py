"""One-time builder for the SelfReflect stopword table (run by the gym author).

The official SelfReflect code skips masked-out words whose mean TF-IDF over the 20 Newsgroups corpus
(sklearn `fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"))`, default
`TfidfVectorizer()`) exceeds 0.012. Words outside that vocabulary are never stopwords. That rule
is a fixed set of words, so it is precomputed here and shipped as `stopwords.json` next to each
evaluator (eval/train/ and eval/test/ each keep their own copy).

    uv run --with scikit-learn==1.7.2 --with numpy python eval/train/build_stopwords.py <sklearn_data_home>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import sklearn
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer

THRESHOLD = 0.012


def main() -> None:
    data_home = sys.argv[1]
    corpus = fetch_20newsgroups(
        subset="all", remove=("headers", "footers", "quotes"), data_home=data_home,
        download_if_missing=True,
    ).data
    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform(corpus)
    names = np.array(vectorizer.get_feature_names_out())
    scores = np.asarray(matrix.mean(axis=0)).flatten()
    stop = sorted(str(w) for w, s in zip(names, scores) if s > THRESHOLD)
    payload = {
        "source": "sklearn fetch_20newsgroups(subset='all', remove=('headers','footers','quotes')), "
                  "TfidfVectorizer() mean score > 0.012 (official SelfReflect TFIDF.is_stopword)",
        "sklearn_version": sklearn.__version__,
        "threshold": THRESHOLD,
        "num_documents": len(corpus),
        "stopwords": stop,
    }
    root = Path(__file__).resolve().parents[2]
    for sub in ("train", "test"):
        (root / "eval" / sub / "stopwords.json").write_text(json.dumps(payload, indent=1) + "\n")
    print(f"{len(stop)} stopwords; e.g. {stop[:40]}")


if __name__ == "__main__":
    main()
