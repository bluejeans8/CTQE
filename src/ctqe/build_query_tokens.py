#!/usr/bin/env python3
"""
Convert expanded query keywords into subword tokens.

Input:
{
  "_id": "...",
  "query": "...",
  "tokens": ["tok1", "tok2", ...]   # Expansion keywords.
}

Output (TSV):
<id>\t<subword tokens separated by spaces>
"""
import json
import os
import sys
from pathlib import Path
from gensim.utils import simple_preprocess
from nltk.stem.snowball import SnowballStemmer
import tiktoken


# ---------- tokenizer & helper ------------------------------------------------
gpt_enc = tiktoken.get_encoding("o200k_base")  # Compatible with GPT-4.1-mini.
stemmer = SnowballStemmer("english")


def tokenize_subword(text: str) -> list[str]:
    """Convert text into deduplicated subword tokens."""
    # 1) Apply preprocessing, lowercasing, punctuation removal, and stemming.
    raw_tokens = simple_preprocess(text, deacc=True, min_len=1)
    processed_tokens = [stemmer.stem(tok) for tok in raw_tokens]

    # 2) Encode each token into subwords.
    final_tokens = []
    for token in processed_tokens:
        # Original token.
        token_ids = gpt_enc.encode(token, disallowed_special=())
        final_tokens.extend(gpt_enc.decode([tid]) for tid in token_ids)

        # Token variant with a leading space.
        new_token_ids = gpt_enc.encode(" " + token, disallowed_special=())
        final_tokens.extend(gpt_enc.decode([tid]) for tid in new_token_ids)

    # 3) Replace spaces with underscores.
    f_final_tokens = [token.replace(' ', '_') for token in final_tokens]

    # 4) Deduplicate tokens.
    f_final_tokens = list(set(f_final_tokens))

    return f_final_tokens
# ------------------------------------------------------------------------------


# Default arguments.
dataset = sys.argv[1] if len(sys.argv) > 1 else "nfcorpus"
model = sys.argv[2] if len(sys.argv) > 2 else "gpt-4.1-mini"
task = sys.argv[3] if len(sys.argv) > 3 else "keywords_prf"

# Paths.
repo_root = Path(__file__).resolve().parents[2]
expansion_root = Path(os.environ.get("CTQE_EXPANSION_DIR", str(repo_root / "data" / "expansion_data")))
output_root = Path(os.environ.get("CTQE_OUTPUT_DIR", str(repo_root / "outputs")))
in_path = expansion_root / dataset / f"{task}_candidates_{model}.jsonl"
legacy_in_path = expansion_root / dataset / f"{dataset}_{task}_candidates_{model}.jsonl"
if not in_path.exists() and legacy_in_path.exists():
    in_path = legacy_in_path
out_path = output_root / "queries" / dataset / model / task / "subword.tsv"
out_path.parent.mkdir(parents=True, exist_ok=True)

# Process the input file.
with in_path.open() as fin, out_path.open("w") as fout:
    for line in fin:
        doc = json.loads(line)
        qid = doc["_id"]
        # Join the token list into a single whitespace-separated string.
        text = " ".join(doc.get("tokens", []))

        # Generate subword tokens.
        subword_tokens = tokenize_subword(text)
        fout.write(f"{qid}\t{' '.join(subword_tokens)}\n")

print(f"✅  TSV saved to {out_path}")
