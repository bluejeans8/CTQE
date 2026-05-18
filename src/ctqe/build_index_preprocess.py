#!/usr/bin/env python3
"""
Convert corpus.jsonl to multifield_docs.jsonl.

Input line format:
{
  "_id": "...",
  "title": "...",
  "text": "...",
  ...
}

Output line format:
{
  "id": "...",
  "contents": "dummy",
  "contents_word": "<title> <text>",
  "contents_subword": "<GPT subword tokens separated by whitespace>"
}
"""
import json
import os
import sys
from pathlib import Path
from gensim.utils import simple_preprocess
from nltk.stem.snowball import SnowballStemmer
import tiktoken
from pyserini.analysis import Analyzer, get_lucene_analyzer
from tqdm import tqdm


word_analyzer = Analyzer(
    get_lucene_analyzer()
)

# Default dataset: nfcorpus.
dataset = sys.argv[1] if len(sys.argv) > 1 else "nfcorpus"


# ---------- tokenizer & helper ------------------------------------------------
gpt_enc = tiktoken.get_encoding("o200k_base")  # Compatible with GPT-4.1-mini.
stemmer    = SnowballStemmer("english")

def tokenize_gpt41_index(text: str) -> list[str]:
    """Convert title+text into GPT-4.1 decoded subword strings."""
    # 1) Apply simple preprocessing, lowercasing, punctuation removal, and stemming.
    tokens = simple_preprocess(text, deacc=True, min_len=1)
    tokens = [stemmer.stem(tok) for tok in tokens]

    # 2) Encode with GPT-4.1 BPE (o200k_base), then decode to subword strings.
    token_ids  = gpt_enc.encode(" ".join(tokens), disallowed_special=())
    token_strs = [gpt_enc.decode([tid]) for tid in token_ids]
    return token_strs
# ------------------------------------------------------------------------------

repo_root = Path(__file__).resolve().parents[2]
data_root = Path(os.environ.get("CTQE_DATA_DIR", str(repo_root / "data" / "datasets")))
output_root = Path(os.environ.get("CTQE_OUTPUT_DIR", str(repo_root / "outputs")))

in_path  = data_root / dataset / "corpus.jsonl"
out_path = output_root / "pretokenized_docs" / dataset / "multifield_docs.jsonl"

# Create the output directory.
out_path.parent.mkdir(parents=True, exist_ok=True)

with in_path.open() as fin:
    total_lines = sum(1 for _ in fin)


with in_path.open() as fin, out_path.open("w") as fout:
    for line in tqdm(fin, total=total_lines):
        doc = json.loads(line)
        _id   = doc["_id"]
        title = doc.get("title", "")
        text  = doc.get("text", "")

        raw = f"{title} {text}".strip()

        word_tokens   = word_analyzer.analyze(raw)
        contents_word = " ".join(word_tokens)

        init_sub_tokens    = tokenize_gpt41_index(raw)
        sub_tokens = []
        for token in init_sub_tokens:
            sub_tokens.append(token.replace(' ', '_'))
        contents_sub  = " ".join(sub_tokens)

        # Write one JSON document per line.
        json_doc = {
            "id":            _id,
            "contents": "dummy",
            "contents_word":  contents_word,
            "contents_subword": contents_sub
        }
        fout.write(json.dumps(json_doc, ensure_ascii=False) + "\n")

print(f"✅  Preprocessing done! Wrote {out_path}")
