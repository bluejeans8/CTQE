#!/usr/bin/env python3
"""
Fuse word and subword search results.

Weighted linear combination:
- Word score: 1/5 * 9 = 1.8
- Subword score: 1.0

Input:
- outputs/runs/{dataset}/{model}/{task}/word.trec
- outputs/runs/{dataset}/{model}/{task}/sub.trec

Output:
- outputs/runs/{dataset}/{model}/{task}/final.trec
"""
import collections
import os
import sys
from pathlib import Path


def read_trec(path):
    """Read a TREC file into qid -> docid -> score."""
    scores = collections.defaultdict(dict)
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            qid, _, docid, _, score, _ = parts
            scores[qid][docid] = float(score)
    return scores


def main():
    dataset = sys.argv[1] if len(sys.argv) > 1 else "nfcorpus"
    model = sys.argv[2] if len(sys.argv) > 2 else "gpt-4.1-mini"
    task = sys.argv[3] if len(sys.argv) > 3 else "keywords_prf"

    # Paths.
    repo_root = Path(__file__).resolve().parents[2]
    output_root = Path(os.environ.get("CTQE_OUTPUT_DIR", str(repo_root / "outputs")))
    runs_dir = output_root / "runs" / dataset / model / task

    run_w = runs_dir / "word.trec"
    run_s = runs_dir / "sub.trec"
    out = runs_dir / "final.trec"

    k = 1000  # Output only the top-k documents.

    # Read search results.
    print("Reading search results...")
    w_scores = read_trec(run_w)
    s_scores = read_trec(run_s)

    # Fuse scores.
    print("Fusing word and subword results...")
    with open(out, 'w') as f_out:
        for qid in w_scores.keys():
            combined = {}

            # Word score with weight 1.8.
            for docid, score in w_scores[qid].items():
                combined[docid] = score * 1/5 * 9

            # Subword score with weight 1.0.
            for docid, score in s_scores[qid].items():
                combined[docid] = combined.get(docid, 0.0) + score * 1

            # Write only the top-k documents in TREC format.
            for rank, (docid, score) in enumerate(
                    sorted(combined.items(), key=lambda x: x[1], reverse=True)[:k], 1):
                f_out.write(f"{qid} Q0 {docid} {rank} {score:.4f} fusion\n")

    print(f"✅  Fusion completed: {out}")


if __name__ == '__main__':
    main()
