# Upcycling Candidate Tokens of Large Language Models for Query Expansion

Official Code Repository for the paper ["Upcycling Candidate Tokens of Large Language Models for Query Expansion"](https://arxiv.org/pdf/2509.02377) (CIKM 2025).

## Abstract

<div align="center">
  <img alt="CTQE Overview" src="./images/CTQE.png" width="500px">
</div>
Query Expansion (QE) improves retrieval performance by enriching queries with related terms. Recently, Large Language Models (LLMs) have been used for QE, but existing methods face a trade-off: generating diverse terms boosts performance but increases computational cost. To address this challenge, we propose Candidate Token Query Expansion (CTQE), which extracts diverse and relevant terms from a single LLM decoding pass by leveraging unselected candidate tokens. These tokens, though not part of the final output, are conditioned on the full query and capture useful information. By aggregating them, CTQE achieves both relevance and diversity without extra inference, reducing overhead and latency. Experiments show that CTQE delivers strong retrieval performance with significantly lower cost, outperforming or comparable to more expensive methods.

## Installation
The code will be released soon!

## Citation
If you found the provided code with our paper useful, we kindly request that you cite our work.
```BibTex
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
