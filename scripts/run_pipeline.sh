#!/bin/bash

# Usage: ./scripts/run_pipeline.sh [dataset] [model] [task]
# Example: ./scripts/run_pipeline.sh nfcorpus gpt-4.1-mini keywords_prf
# Default: nfcorpus gpt-4.1-mini keywords_prf

DATASET=${1:-nfcorpus}
MODEL=${2:-gpt-4.1-mini}
TASK=${3:-keywords_prf}

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
ROOT_DIR="$( cd "${SCRIPT_DIR}/.." && pwd )"
export CTQE_OUTPUT_DIR="${CTQE_OUTPUT_DIR:-${ROOT_DIR}/outputs}"
RUNS_DIR="${CTQE_OUTPUT_DIR}/runs/${DATASET}/${MODEL}/${TASK}"

echo "========================================="
echo "CTQE Search Pipeline"
echo "========================================="
echo "Dataset: ${DATASET}"
echo "Model: ${MODEL}"
echo "Task: ${TASK}"
echo ""

# Step 1: Convert expanded queries into word-query TSV format.
echo "Step 1/5: Building word query TSV..."
python "${ROOT_DIR}/src/ctqe/build_query_word_tsv.py" "${DATASET}" "${MODEL}" "${TASK}"

if [ $? -ne 0 ]; then
    echo "❌  Failed to build word query TSV"
    exit 1
fi

# Step 2: Convert expanded query tokens into subword-query TSV format.
echo ""
echo "Step 2/5: Building subword query tokens..."
python "${ROOT_DIR}/src/ctqe/build_query_tokens.py" "${DATASET}" "${MODEL}" "${TASK}"

if [ $? -ne 0 ]; then
    echo "❌  Failed to build subword query tokens"
    exit 1
fi

# Step 3: Run search with the Pyserini CLI.
echo ""
echo "Step 3/5: Running BM25 search..."
"${SCRIPT_DIR}/run_search.sh" "${DATASET}" "${MODEL}" "${TASK}"

if [ $? -ne 0 ]; then
    echo "❌  Search failed"
    exit 1
fi

# Step 4: Fusion
echo ""
echo "Step 4/5: Fusing word and subword results..."
python "${ROOT_DIR}/src/ctqe/build_fusion.py" "${DATASET}" "${MODEL}" "${TASK}"

if [ $? -ne 0 ]; then
    echo "❌  Fusion failed"
    exit 1
fi

# Step 5: Evaluation
echo ""
echo "Step 5/5: Evaluating results..."

# Evaluation script selection.
if [ "$DATASET" = "trec19" ]; then
    EVAL_SCRIPT="dl19-passage"
elif [ "$DATASET" = "trec20" ]; then
    EVAL_SCRIPT="dl20-passage"
else
    EVAL_SCRIPT="beir-v1.0.0-${DATASET}-test"
fi

echo "Evaluation script: ${EVAL_SCRIPT}"
echo ""

echo "--- Word Results ---"
python -m pyserini.eval.trec_eval -c -m recip_rank.10 -m ndcg_cut.10 -m recall.100,1000 "${EVAL_SCRIPT}" "${RUNS_DIR}/word.trec"
if [ $? -ne 0 ]; then
    echo "❌  Word evaluation failed"
    exit 1
fi

echo ""
echo "--- Subword Results ---"
python -m pyserini.eval.trec_eval -c -m recip_rank.10 -m ndcg_cut.10 -m recall.100,1000 "${EVAL_SCRIPT}" "${RUNS_DIR}/sub.trec"
if [ $? -ne 0 ]; then
    echo "❌  Subword evaluation failed"
    exit 1
fi

echo ""
echo "--- Fusion Results ---"
python -m pyserini.eval.trec_eval -c -m recip_rank.10 -m ndcg_cut.10 -m recall.100,1000 "${EVAL_SCRIPT}" "${RUNS_DIR}/final.trec"
if [ $? -ne 0 ]; then
    echo "❌  Fusion evaluation failed"
    exit 1
fi

echo ""
echo "========================================="
echo "✅  Pipeline completed successfully!"
echo "========================================="
echo "Results saved to:"
echo "  - ${RUNS_DIR}/word.trec"
echo "  - ${RUNS_DIR}/sub.trec"
echo "  - ${RUNS_DIR}/final.trec"
