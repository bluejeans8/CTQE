#!/bin/bash

# Usage: ./scripts/run_all.sh [dataset] [model] [task]
# Example: ./scripts/run_all.sh nfcorpus gpt-4.1-mini keywords_prf
# Default: nfcorpus gpt-4.1-mini keywords_prf

set -e

DATASET=${1:-nfcorpus}
MODEL=${2:-gpt-4.1-mini}
TASK=${3:-keywords_prf}

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
ROOT_DIR="$( cd "${SCRIPT_DIR}/.." && pwd )"
export CTQE_OUTPUT_DIR="${CTQE_OUTPUT_DIR:-${ROOT_DIR}/outputs}"
DATA_DIR="${CTQE_DATA_DIR:-${ROOT_DIR}/data/datasets}"
EXPANSION_DIR="${CTQE_EXPANSION_DIR:-${ROOT_DIR}/data/expansion_data}"

echo "========================================="
echo "CTQE End-to-End Pipeline"
echo "========================================="
echo "Dataset: ${DATASET}"
echo "Model: ${MODEL}"
echo "Task: ${TASK}"
echo "Output: ${CTQE_OUTPUT_DIR}"
echo ""

echo "Preflight: checking Python dependencies..."
if ! python -c "import pyserini, tiktoken, gensim, nltk, tqdm" >/dev/null 2>&1; then
    echo "❌  Missing Python dependencies. Run: pip install -r requirements.txt"
    exit 1
fi

echo "Preflight: checking input files..."
CORPUS_FILE="${DATA_DIR}/${DATASET}/corpus.jsonl"
WORD_EXPANSION_FILE="${EXPANSION_DIR}/${DATASET}/${TASK}_${MODEL}.jsonl"
TOKEN_EXPANSION_FILE="${EXPANSION_DIR}/${DATASET}/${TASK}_candidates_${MODEL}.jsonl"
LEGACY_WORD_EXPANSION_FILE="${EXPANSION_DIR}/${DATASET}/${DATASET}_${TASK}_${MODEL}.jsonl"
LEGACY_TOKEN_EXPANSION_FILE="${EXPANSION_DIR}/${DATASET}/${DATASET}_${TASK}_candidates_${MODEL}.jsonl"

if [ ! -f "${CORPUS_FILE}" ]; then
    echo "❌  Missing corpus file: ${CORPUS_FILE}"
    exit 1
fi

if [ ! -f "${WORD_EXPANSION_FILE}" ] && [ ! -f "${LEGACY_WORD_EXPANSION_FILE}" ]; then
    echo "❌  Missing word expansion file: ${WORD_EXPANSION_FILE}"
    echo "    Legacy fallback also not found: ${LEGACY_WORD_EXPANSION_FILE}"
    exit 1
fi

if [ ! -f "${TOKEN_EXPANSION_FILE}" ] && [ ! -f "${LEGACY_TOKEN_EXPANSION_FILE}" ]; then
    echo "❌  Missing candidate token expansion file: ${TOKEN_EXPANSION_FILE}"
    echo "    Legacy fallback also not found: ${LEGACY_TOKEN_EXPANSION_FILE}"
    exit 1
fi

echo "✅  Preflight checks passed"
echo ""

echo "Step 1/2: Building index..."
"${SCRIPT_DIR}/build_index.sh" "${DATASET}"

echo ""
echo "Step 2/2: Running retrieval pipeline..."
"${SCRIPT_DIR}/run_pipeline.sh" "${DATASET}" "${MODEL}" "${TASK}"

echo ""
echo "========================================="
echo "✅  End-to-end pipeline completed!"
echo "========================================="
