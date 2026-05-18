#!/bin/bash

# Usage: ./scripts/run_search.sh [dataset] [model] [task]
# Example: ./scripts/run_search.sh nfcorpus gpt-4.1-mini keywords_prf
# Default: nfcorpus gpt-4.1-mini keywords_prf

DATASET=${1:-nfcorpus}
MODEL=${2:-gpt-4.1-mini}
TASK=${3:-keywords_prf}
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
ROOT_DIR="$( cd "${SCRIPT_DIR}/.." && pwd )"
OUTPUT_DIR="${CTQE_OUTPUT_DIR:-${ROOT_DIR}/outputs}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-dummy}"

# Paths.
INDEX_DIR="${OUTPUT_DIR}/indexes/${DATASET}"
QUERY_DIR="${OUTPUT_DIR}/queries/${DATASET}/${MODEL}/${TASK}"
QUERY_WORD="${QUERY_DIR}/word.tsv"
QUERY_SUBWORD="${QUERY_DIR}/subword.tsv"
RUNS_DIR="${OUTPUT_DIR}/runs/${DATASET}/${MODEL}/${TASK}"

# Create the runs directory.
mkdir -p "${RUNS_DIR}"

echo "========================================="
echo "Running BM25 Search"
echo "========================================="
echo "Dataset: ${DATASET}"
echo "Model: ${MODEL}"
echo "Task: ${TASK}"
echo "Index: ${INDEX_DIR}"
echo ""

# Search the word field.
echo "[1/2] Searching contents_word field..."
python -m pyserini.search.lucene \
  --index "${INDEX_DIR}" \
  --topics "${QUERY_WORD}" \
  --fields contents_word=1.0 \
  --batch-size 64 --threads 8 --hits 1000 \
  --output "${RUNS_DIR}/word.trec" --output-format trec --remove-query

if [ $? -ne 0 ]; then
    echo "❌  Word search failed"
    exit 1
fi

echo "✅  Word search completed: ${RUNS_DIR}/word.trec"
echo ""

# Search the subword field.
echo "[2/2] Searching contents_subword field..."
python -m pyserini.search.lucene \
  --index "${INDEX_DIR}" \
  --topics "${QUERY_SUBWORD}" \
  --fields contents_subword=1.0 \
  --pretokenized \
  --bm25 --k1 1.2 --b 0.75 \
  --batch-size 64 --threads 8 --hits 1000 \
  --output "${RUNS_DIR}/sub.trec" --output-format trec --remove-query

if [ $? -ne 0 ]; then
    echo "❌  Subword search failed"
    exit 1
fi

echo "✅  Subword search completed: ${RUNS_DIR}/sub.trec"
echo ""
echo "========================================="
echo "✅  Search completed successfully!"
echo "========================================="
