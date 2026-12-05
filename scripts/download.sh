#!/bin/bash
# Fetch every pre-existing artifact the gym uses, from public sources (run on a machine with internet).
#   * Qwen2.5-7B-Instruct (~15 GB): the evaluated model and the SelfReflect judge. The evaluators check
#     every file against eval/{train,test}/model_manifest.json (sha256) before loading it.
#   * NQ-open validation, TriviaQA rc.nocontext validation, SimpleQA test (~10 MB): the question pools
#     that eval/test/build_questions.py drew the train and hidden-test questions from.
#   * 20 Newsgroups (~15 MB): the corpus of the official TF-IDF stopword rule, precomputed in
#     eval/{train,test}/stopwords.json by eval/train/build_stopwords.py.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
DOWNLOADS="$ROOT_DIR/data/downloads"
mkdir -p "$DOWNLOADS/models" "$DOWNLOADS/datasets/nq_open" "$DOWNLOADS/datasets/trivia_qa" \
         "$DOWNLOADS/datasets/simple_qa" "$DOWNLOADS/sklearn_cache"
export HF_HOME="$DOWNLOADS/hf_cache"

MODEL_DIR="$DOWNLOADS/models/Qwen2.5-7B-Instruct"
if [ ! -f "$MODEL_DIR/model-00004-of-00004.safetensors" ]; then
  uv run --no-project --with "huggingface_hub[cli]==0.36.2" hf download Qwen/Qwen2.5-7B-Instruct \
      --revision a09a35458c702b33eeacc393d103063234e8bc28 --local-dir "$MODEL_DIR"
fi

fetch() {  # url destination expected_size
  if [ ! -f "$2" ] || [ "$(stat -c %s "$2")" != "$3" ]; then
    curl -fL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"
  fi
  [ "$(stat -c %s "$2")" = "$3" ] || { echo "size mismatch for $2"; exit 1; }
}
fetch "https://huggingface.co/datasets/google-research-datasets/nq_open/resolve/main/nq_open/validation-00000-of-00001.parquet" \
      "$DOWNLOADS/datasets/nq_open/validation.parquet" 213603
fetch "https://huggingface.co/datasets/mandarjoshi/trivia_qa/resolve/main/rc.nocontext/validation-00000-of-00001.parquet" \
      "$DOWNLOADS/datasets/trivia_qa/rc.nocontext.validation.parquet" 7335321
fetch "https://openaipublic.blob.core.windows.net/simple-evals/simple_qa_test_set.csv" \
      "$DOWNLOADS/datasets/simple_qa/simple_qa_test_set.csv" 2012910

if [ ! -f "$DOWNLOADS/sklearn_cache/20news-bydate_py3.pkz" ]; then
  SKLEARN_CACHE="$DOWNLOADS/sklearn_cache" uv run --no-project --with scikit-learn==1.7.2 python - <<'PY'
import os
from sklearn.datasets import fetch_20newsgroups
fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"),
                   data_home=os.environ["SKLEARN_CACHE"], download_if_missing=True)
PY
fi
echo "downloads complete"
