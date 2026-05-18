# Upcycling Candidate Tokens of Large Language Models for Query Expansion

Official code repository for the paper ["Upcycling Candidate Tokens of Large Language Models for Query Expansion"](https://arxiv.org/pdf/2509.02377) (CIKM 2025).

<div align="center">
  <img alt="CTQE Overview" src="./images/CTQE.png" width="500px">
</div>

## Abstract

Query Expansion (QE) improves retrieval performance by enriching queries with related terms. Recently, Large Language Models (LLMs) have been used for QE, but existing methods face a trade-off: generating diverse terms boosts performance but increases computational cost. To address this challenge, we propose Candidate Token Query Expansion (CTQE), which extracts diverse and relevant terms from a single LLM decoding pass by leveraging unselected candidate tokens. These tokens, though not part of the final output, are conditioned on the full query and capture useful information. By aggregating them, CTQE achieves both relevance and diversity without extra inference, reducing overhead and latency. Experiments show that CTQE delivers strong retrieval performance with significantly lower cost, outperforming or comparable to more expensive methods.

## Overview

This repository contains a Pyserini-based retrieval pipeline for CTQE. Shell entrypoints live in `scripts/`, Python implementation code lives in `src/ctqe/`, and generated artifacts are written under `outputs/`.

The pipeline builds a multi-field Lucene index with two document fields:

- `contents_word`: word-level text analyzed with the default Lucene analyzer.
- `contents_subword`: subword-level text tokenized with the `o200k_base` tokenizer used by GPT-4.1-mini-compatible models.

It then creates word and subword query files, runs BM25 retrieval on both fields, fuses the scores, and evaluates the generated TREC run files.

## Repository Layout

```text
CTQE/
├── README.md
├── requirements.txt
├── images/
│   └── CTQE.png
├── scripts/
│   ├── run_all.sh
│   ├── build_index.sh
│   ├── run_pipeline.sh
│   └── run_search.sh
├── src/
│   └── ctqe/
│       ├── __init__.py
│       ├── build_index_preprocess.py
│       ├── build_query_word_tsv.py
│       ├── build_query_tokens.py
│       └── build_fusion.py
├── examples/
└── outputs/                    # Generated files, ignored by git
    ├── pretokenized_docs/
    ├── indexes/
    ├── queries/
    └── runs/
```

## Setup

```bash
pip install -r requirements.txt
```

Pyserini also requires a compatible Java runtime.

## Data Layout

By default, the scripts read expansion JSONL files from this repository and read corpora from `data/datasets/`:

```text
data/
├── datasets/
│   └── {dataset}/
│       └── corpus.jsonl
└── expansion_data/
    └── {dataset}/
        ├── {task}_{model}.jsonl
        └── {task}_candidates_{model}.jsonl
```

Expansion JSONL files under `data/expansion_data/` are intended to be versioned with the repository. Corpus files under `data/datasets/` are ignored because benchmark corpora are larger and can be downloaded or stored externally.

You can override these paths without editing code:

```bash
export CTQE_DATA_DIR=/path/to/beir_datasets
export CTQE_EXPANSION_DIR=/path/to/expansion_data
export CTQE_OUTPUT_DIR=/path/to/outputs
```

If `CTQE_OUTPUT_DIR` is not set, generated files are saved to `./outputs`.

Generated query TSV files are not committed. They are recreated from `data/expansion_data/.../*.jsonl` and written to:

```text
outputs/queries/{dataset}/{model}/{task}/word.tsv
outputs/queries/{dataset}/{model}/{task}/subword.tsv
```

### Corpus Format

`src/ctqe/build_index_preprocess.py` expects `{dataset}/corpus.jsonl` with one JSON object per line:

```json
{
  "_id": "doc123",
  "title": "Document Title",
  "text": "Document content..."
}
```

### Expansion Formats

`src/ctqe/build_query_word_tsv.py` reads:

```text
{task}_{model}.jsonl
```

Expected line format:

```json
{
  "_id": "query123",
  "query": "original query",
  "text": "expanded query text"
}
```

`src/ctqe/build_query_tokens.py` reads:

```text
{task}_candidates_{model}.jsonl
```

Expected line format:

```json
{
  "_id": "query123",
  "query": "original query",
  "tokens": ["candidate", "token", "list"]
}
```

## Build the Index

```bash
./scripts/build_index.sh
```

The default dataset is `nfcorpus`. To use another dataset:

```bash
./scripts/build_index.sh scifact
```

Generated files:

```text
outputs/pretokenized_docs/{dataset}/multifield_docs.jsonl
outputs/indexes/{dataset}/
```

## Run Retrieval

```bash
./scripts/run_pipeline.sh
```

Defaults:

```text
dataset = nfcorpus
model   = gpt-4.1-mini
task    = keywords_prf
```

Custom usage:

```bash
./scripts/run_pipeline.sh <dataset> <model> <task>
```

Example:

```bash
./scripts/run_pipeline.sh scifact gpt-4.1-mini keywords_prf
```

Generated files:

```text
outputs/queries/{dataset}/{model}/{task}/word.tsv
outputs/queries/{dataset}/{model}/{task}/subword.tsv
outputs/runs/{dataset}/{model}/{task}/word.trec
outputs/runs/{dataset}/{model}/{task}/sub.trec
outputs/runs/{dataset}/{model}/{task}/final.trec
```

Each run is written in TREC format:

```text
<query_id> Q0 <doc_id> <rank> <score> <run_tag>
```

## Run Everything

After preparing the corpus and expansion files, use `run_all.sh` to build the index and run retrieval in one command:

```bash
./scripts/run_all.sh <dataset> <model> <task>
```

Example:

```bash
./scripts/run_all.sh nfcorpus gpt-4.1-mini keywords_prf
```

## Scripts

- `scripts/build_index.sh`: runs preprocessing and builds a Lucene index with Pyserini.
- `scripts/run_search.sh`: searches `contents_word` and `contents_subword`, producing `word.trec` and `sub.trec`.
- `scripts/run_pipeline.sh`: runs query construction, search, fusion, and evaluation.
- `scripts/run_all.sh`: builds the index, then runs the full retrieval pipeline.
- `src/ctqe/build_index_preprocess.py`: converts `corpus.jsonl` into multi-field pretokenized JSONL.
- `src/ctqe/build_query_word_tsv.py`: creates `word.tsv` from expanded query text, repeating the original query five times following the MUZI-style weighting used in this code.
- `src/ctqe/build_query_tokens.py`: creates `subword.tsv` from CTQE candidate tokens.
- `src/ctqe/build_fusion.py`: fuses word and subword scores into `final.trec` with `1.8 * word_score + 1.0 * subword_score`.

## Evaluation

`scripts/run_pipeline.sh` evaluates word, subword, and fused runs with:

```bash
python -m pyserini.eval.trec_eval -c \
  -m recip_rank.10 \
  -m ndcg_cut.10 \
  -m recall.100,1000 \
  <eval_script> <run_file>
```

The script maps `trec19` to `dl19-passage`, `trec20` to `dl20-passage`, and all other datasets to:

```text
beir-v1.0.0-{dataset}-test
```

## Citation

If you found the provided code with our paper useful, we kindly request that you cite our work.

```bibtex
@inproceedings{kim2025ctqe,
      author={Jinseok Kim and
             Sukmin Cho and
             Soyeong Jeong and
             Sangyeop Kim and
             Sungzoon Cho},
      title={Upcycling Candidate Tokens of Large Language Models for Query Expansion}, 
      booktitle={CIKM},
      year={2025},
      url={https://arxiv.org/abs/2509.02377}
}
```
