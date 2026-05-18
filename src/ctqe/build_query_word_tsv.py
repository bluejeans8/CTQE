#!/usr/bin/env python3
"""
Convert expanded queries into word-query TSV format using the MUZI-style method.

Input: {task}_{model}.jsonl
{
  "_id": "...",
  "query": "...",
  "text": "expanded keywords..."
}

Output (TSV):
<id>\t<expanded_query>
"""
import json
import os
import sys
from pathlib import Path

# Default arguments.
dataset = sys.argv[1] if len(sys.argv) > 1 else "nfcorpus"
model = sys.argv[2] if len(sys.argv) > 2 else "gpt-4.1-mini"
task = sys.argv[3] if len(sys.argv) > 3 else "keywords_prf"

# Paths.
repo_root = Path(__file__).resolve().parents[2]
expansion_root = Path(os.environ.get("CTQE_EXPANSION_DIR", str(repo_root / "data" / "expansion_data")))
output_root = Path(os.environ.get("CTQE_OUTPUT_DIR", str(repo_root / "outputs")))
in_path = expansion_root / dataset / f"{task}_{model}.jsonl"
legacy_in_path = expansion_root / dataset / f"{dataset}_{task}_{model}.jsonl"
if not in_path.exists() and legacy_in_path.exists():
    in_path = legacy_in_path
out_path = output_root / "queries" / dataset / model / task / "word.tsv"
out_path.parent.mkdir(parents=True, exist_ok=True)

# Process the input file.
with in_path.open() as fin, out_path.open("w") as fout:
    for line in fin:
        doc = json.loads(line)
        qid = doc["_id"]
        query = doc.get("query", "")
        text = doc.get("text", "").replace("\n", " ")

        # MUZI-style weighting: repeat the query five times and append expansion keywords.
        ld = 5
        expanded_query = (query + ' ') * ld + text

        fout.write(f"{qid}\t{expanded_query}\n")

print(f"✅  Word query TSV saved to {out_path}")
