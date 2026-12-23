#!/usr/bin/env bash
# Downloads the LLM-NodeJS "medium" dataset (original code + 4 variants, ~890 MB unzipped)
# and the 500-sample GPT validation set released by the paper's authors.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
BASE=https://github.com/LLM-NodeJS-dataset/LLM-NodeJS-dataset

curl -L -o data/raw/medium.zip "$BASE/releases/download/LLM-NodeJS-medium/LLM-NodeJS-medium.json.zip"
unzip -o data/raw/medium.zip -d data/raw && rm data/raw/medium.zip
curl -L -o data/raw/500_validation_dataset.json "$BASE/raw/main/500_validation_dataset.json"
ls -lh data/raw
