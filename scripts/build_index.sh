#!/bin/bash

# Usage: ./scripts/build_index.sh [dataset]
# Example: ./scripts/build_index.sh scifact
# Default: nfcorpus

DATASET=${1:-nfcorpus}

echo "Using dataset: ${DATASET}"
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
ROOT_DIR="$( cd "${SCRIPT_DIR}/.." && pwd )"
export CTQE_OUTPUT_DIR="${CTQE_OUTPUT_DIR:-${ROOT_DIR}/outputs}"
OUTPUT_DIR="${CTQE_OUTPUT_DIR}"

echo "Step 1/2: Preprocessing corpus..."
python "${ROOT_DIR}/src/ctqe/build_index_preprocess.py" "${DATASET}"

if [ $? -ne 0 ]; then
    echo "❌  Preprocessing failed. Check the error message above."
    exit 1
fi

echo ""
echo "Step 2/2: Building Lucene index..."

# Create the indexes directory.
mkdir -p "${OUTPUT_DIR}/indexes"

python -m pyserini.index.lucene \
  --collection JsonCollection \
  --input "${OUTPUT_DIR}/pretokenized_docs/${DATASET}" \
  --index "${OUTPUT_DIR}/indexes/${DATASET}" \
  --generator DefaultLuceneDocumentGenerator \
  --pretokenized \
  --fields contents_word contents_subword \
  --storePositions --storeDocvectors --storeRaw

if [ $? -ne 0 ]; then
    echo "❌  Indexing failed. Check the error message above."
    exit 1
fi

echo "✅  Index created at ${OUTPUT_DIR}/indexes/${DATASET}"
