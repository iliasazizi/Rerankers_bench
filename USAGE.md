# How to reproduce the benchmarks

This guide shows how to install dependencies in a fresh conda environment and run each retrieval/reranking approach included in `benchmark.py` across the supported datasets (MS MARCO, FiQA, TREC-COVID, NFCorpus).

## 1) Install dependencies with conda

Run the helper script to create/activate a conda environment and install requirements. By default it installs CPU PyTorch and FAISS; set `TORCH_VARIANT=gpu` and `FAISS_PACKAGE=faiss-gpu` for CUDA builds.

```bash
./scripts/bootstrap_conda.sh rerankers-msmarco
conda activate rerankers-msmarco
# optional GPU build
# TORCH_VARIANT=gpu FAISS_PACKAGE=faiss-gpu ./scripts/bootstrap_conda.sh rerankers-msmarco
```

You will need a Hugging Face token for gated datasets or higher download limits:

```bash
export HF_TOKEN=hf_your_token_here
```

## 2) Common parameters

All commands use the same flags (shown with their defaults):

- `--dataset` (`msmarco` | `fiqa` | `trec-covid` | `nfcorpus`): choose the evaluation set.
- `--sample-size` (100): number of queries to sample; higher values stabilize metrics.
- `--batch-size` (32): batch size for cross-encoder rerankers.
- `--retrieval-batch-size` (64): embedding batch size for dense retrieval and the FAISS stage in two-stage runs.
- `--retrieval-top-k` (20): how many FAISS hits a cross-encoder reranks in the two-stage pipeline.
- `--hf-token` (optional): Hugging Face token for dataset downloads.
- `--output` (`results/leaderboard.csv`): path to save the leaderboard.

## 3) Run individual approaches

### Cross-encoder rerankers only

Evaluates the full reranker suite directly over each query's candidate passages.

```bash
python benchmark.py --dataset msmarco --sample-size 200 --batch-size 32 \
  --output results/msmarco_rerankers.csv --hf-token $HF_TOKEN
```

### Semantic retrieval with FAISS

Runs dense retrieval using `sentence-transformers/msmarco-MiniLM-L-6-v3` and a FlatL2 index per query.

```bash
python benchmark.py --dataset fiqa --sample-size 100 --retrieval-batch-size 64 \
  --output results/fiqa_faiss.csv --hf-token $HF_TOKEN
```

### BM25 lexical retrieval

Benchmarks a BM25Okapi baseline over whitespace-tokenized passages.

```bash
python benchmark.py --dataset trec-covid --sample-size 100 \
  --output results/trec_bm25.csv --hf-token $HF_TOKEN
```

### Two-stage FAISS + reranker

First retrieves with FAISS, then reranks the top hits with a cross-encoder (default `cross-encoder/ms-marco-MiniLM-L-4-v2`). Tune `--retrieval-top-k` to balance speed and quality.

```bash
python benchmark.py --dataset nfcorpus --sample-size 200 --retrieval-top-k 30 \
  --batch-size 32 --retrieval-batch-size 64 \
  --output results/nfcorpus_two_stage.csv --hf-token $HF_TOKEN
```

## 4) Comparing outputs

Leaderboards are saved as CSVs with columns: `model`, `mrr`, `ndcg`, `avg_query_latency`, `throughput_qps`, and `dataset`. Load and compare them with pandas:

```bash
python - <<'PY'
import pandas as pd
leaderboard = pd.read_csv('results/msmarco_rerankers.csv')
print(leaderboard.sort_values('mrr', ascending=False).head())
PY
```

These steps reproduce the experiments on any supported dataset; adjust sample sizes and batch sizes to trade off accuracy and runtime.
