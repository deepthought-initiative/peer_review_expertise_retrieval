# Reviewer discovery experiments

This directory contains the public code and anonymized outputs for
the reviewer--proposal experiments for the publication titled "Benchmarking Expertise Retrieval for Peer Review: Evaluating Statistical and Neural Representations for the Reviewer Assignment Problem". The original ESO proposal and
reviewer information are not publicly released. The files in `data/` contain anonymized
labels, ground-truth mapping, and score matrices computed from the the private
ESO data. We provide anonymous data so that the reported benchmark metrics can be evaluated
without exposing raw text or reviewer identities.

## Contents

- `scripts/score_matrices.py` contains the scoring implementation for
  TF-IDF, LDA, SentenceTransformer, and SPECTER2 representations. It accepts
  proposal text and reviewer paper text as input.
- `scripts/fetch_ads_papers.py` contains functions for ADS publication querying, deadline
  filtering, profile-size/year ablations, and HST/JWST ADS-based dataset builder.
- `benchmark_score_matrices.ipynb` loads the released anonymized matrices and
  evaluates ranking metrics, NDCG, and the figures used in the publication.
- `llm_experiments.ipynb` documents the LLM prompts, request settings, and scoring
  formats. API calls are disabled by default.
- `real_data_ablation_example.ipynb` presents the ablation workflow using
  the synthetic dataset as an example.
- `data/` contains only anonymized data, specifically score matrices, not proposal text, paper text,
  reviewer names, or ESO identifiers.

## Installation

```bash
python -m pip install -r requirements.txt
```

The TF-IDF method only needs NumPy, pandas, SciPy, and scikit-learn. LDA,
SentenceTransformer, SPECTER2, ADS retrieval, and LLM experiments require the
additional packages listed in `requirements.txt` and may require downloaded
models, an ADS token (`ADS_DEV_KEY`), or an OpenAI key (`OPENAI_API_KEY`).

The notebooks use fixed random seeds where the underlying method supports
them. As model downloads, API responses, and ADS records can change over time, then
the released matrices are the outputs from the paper's private
ESO run before publishing.
