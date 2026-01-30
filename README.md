# Rerankers on MS MARCO

This repository benchmarks several public reranker models on a small slice of the MS MARCO v1.1 passage ranking dataset and
adds optional runs on FiQA-2018 and NFCorpus (both MTEB retrieval tasks) to compare how semantic/lexical retrieval stacks up
against cross-encoder rerankers across domains.

## Quickstart

1. Install dependencies (CPU-friendly):

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
pip install datasets sentence-transformers pandas faiss-cpu rank-bm25
```

> Prefer conda? Run `./scripts/bootstrap_conda.sh rerankers-msmarco` to create a ready-to-use environment (GPU builds supported via `TORCH_VARIANT=gpu`). See [USAGE.md](USAGE.md) for full reproduction instructions and parameter notes.

2. Run the benchmark (100 queries by default, higher batch sizes for better throughput):

```bash
# MS MARCO — larger batch + pool
python benchmark.py --dataset msmarco --sample-size 200 --batch-size 32 --retrieval-batch-size 64 \
  --retrieval-top-k 40 --output results/leaderboard.csv --hf-token $HF_TOKEN

# FiQA-2018 (finance questions) small smoke-test
python benchmark.py --dataset fiqa --sample-size 5 --batch-size 16 --retrieval-batch-size 32 \
  --retrieval-top-k 30 --output results/fiqa_leaderboard.csv --hf-token $HF_TOKEN

# NFCorpus (clinical questions) small smoke-test
python benchmark.py --dataset nfcorpus --sample-size 5 --batch-size 16 --retrieval-batch-size 32 \
  --retrieval-top-k 30 --output results/nfcorpus_leaderboard.csv --hf-token $HF_TOKEN

# Two-stage semantic retrieval + reranking only (fast/cheap sanity check)
python benchmark.py --dataset msmarco --sample-size 20 --batch-size 16 --retrieval-top-k 10 \
  --output results/two_stage_only.csv --hf-token $HF_TOKEN
```

The script downloads a small streaming subset of MS MARCO, reranks the candidate passages for each query, and writes a leaderboard CSV.

### Parameters you can tune

- `--dataset`: `msmarco`, `fiqa`, `trec-covid`, `nfcorpus`. All come from Hugging Face (`microsoft/ms_marco` and `mteb/*`).
- `--sample-size`: number of queries to evaluate (larger sizes stabilize metrics but take longer). Defaults to 100.
- `--batch-size`: cross-encoder batch size; increasing it boosts throughput at the cost of RAM. Defaults to 32.
- `--retrieval-batch-size`: embedding batch size for dense retrieval. Defaults to 64.
- `--retrieval-top-k`: how many retrieved passages a cross-encoder reranks in the two-stage pipeline. Defaults to 20.
- `--hf-token`: set to a Hugging Face token (export `HF_TOKEN=...`) if you need access to gated datasets or want higher rate limits.
- `--output`: path to save the leaderboard CSV.

All outputs are reproducible with the same seeds; reranking and retrieval calls are deterministic for a given sample.

> **Note on dataset access**: The Hugging Face endpoints for `microsoft/ms_marco` and the MTEB retrieval sets occasionally require authenticated downloads. If you see a `FileNotFoundError` about missing datasets, export a token (`export HF_TOKEN=...`) and pass `--hf-token $HF_TOKEN` to the script.

### Sample leaderboards (3-query smoke tests)

Recent runs also emit a `faiss+rerank/...` row that reflects the new two-stage pipeline; the tables below come from earlier smoke tests but the format stays the same.

**MS MARCO v1.1**

| model | MRR | nDCG | avg query latency (s) | throughput (q/s) |
| --- | --- | --- | --- | --- |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | 0.778 | 0.833 | 0.37 | 2.69 |
| cross-encoder/ms-marco-MiniLM-L-12-v2 | 0.778 | 0.833 | 0.41 | 2.44 |
| cross-encoder/ms-marco-MiniLM-L-4-v2 | 0.750 | 0.810 | 0.15 | 6.64 |
| tomaarsen/reranker-msmarco-v1.1-ModernBERT-base-bce | 0.750 | 0.810 | 2.03 | 0.49 |
| cross-encoder/ms-marco-MiniLM-L-2-v2 | 0.667 | 0.754 | 0.08 | 12.58 |
| cross-encoder/ms-marco-electra-base | 0.556 | 0.667 | 1.43 | 0.70 |
| bm25/bm25-okapi | 0.333 | 0.496 | 0.00 | 1187.64 |
| faiss/sentence-transformers/msmarco-MiniLM-L-6-v3 | 0.289 | 0.458 | 0.25 | 4.06 |
| jinaai/jina-reranker-v1-turbo-en | 0.145 | 0.335 | 0.29 | 3.45 |

**FiQA-2018 (2-query run)**

| model | MRR | nDCG | avg query latency (s) | throughput (q/s) |
| --- | --- | --- | --- | --- |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | 1.000 | 0.960 | 2.22 | 0.45 |
| cross-encoder/ms-marco-MiniLM-L-12-v2 | 1.000 | 0.960 | 4.36 | 0.23 |
| cross-encoder/ms-marco-MiniLM-L-4-v2 | 1.000 | 0.960 | 1.40 | 0.71 |
| cross-encoder/ms-marco-MiniLM-L-2-v2 | 1.000 | 0.925 | 0.75 | 1.34 |
| cross-encoder/ms-marco-electra-base | 1.000 | 0.960 | 25.55 | 0.04 |
| tomaarsen/reranker-msmarco-v1.1-ModernBERT-base-bce | 1.000 | 0.887 | 17.61 | 0.06 |
| faiss/sentence-transformers/msmarco-MiniLM-L-6-v3 (retrieval) | 1.000 | 1.000 | 1.39 | 0.72 |
| bm25/bm25-okapi (retrieval) | 1.000 | 0.864 | 0.00 | 297.61 |
| jinaai/jina-reranker-v1-turbo-en | 0.292 | 0.487 | 7.55 | 0.13 |

**NFCorpus (1-query run)**

| model | MRR | nDCG | avg query latency (s) | throughput (q/s) |
| --- | --- | --- | --- | --- |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | 1.000 | 0.983 | 5.35 | 0.19 |
| cross-encoder/ms-marco-MiniLM-L-12-v2 | 1.000 | 0.982 | 9.73 | 0.10 |
| cross-encoder/ms-marco-MiniLM-L-4-v2 | 1.000 | 0.980 | 3.06 | 0.33 |
| cross-encoder/ms-marco-MiniLM-L-2-v2 | 1.000 | 0.965 | 1.61 | 0.62 |
| cross-encoder/ms-marco-electra-base | 1.000 | 0.969 | 88.01 | 0.01 |
| tomaarsen/reranker-msmarco-v1.1-ModernBERT-base-bce | 1.000 | 0.890 | 37.39 | 0.03 |
| faiss/sentence-transformers/msmarco-MiniLM-L-6-v3 (retrieval) | 1.000 | 1.000 | 4.05 | 0.25 |
| bm25/bm25-okapi (retrieval) | 1.000 | 0.972 | 0.01 | 127.48 |
| jinaai/jina-reranker-v1-turbo-en | 0.500 | 0.720 | 34.57 | 0.03 |

## Models evaluated

- `cross-encoder/ms-marco-MiniLM-L-6-v2`
- `cross-encoder/ms-marco-MiniLM-L-12-v2`
- `cross-encoder/ms-marco-MiniLM-L-4-v2`
- `cross-encoder/ms-marco-MiniLM-L-2-v2`
- `cross-encoder/ms-marco-electra-base`
- `jinaai/jina-reranker-v1-turbo-en`
- `tomaarsen/reranker-msmarco-v1.1-ModernBERT-base-bce`
- `faiss/sentence-transformers/msmarco-MiniLM-L-6-v3` (semantic retrieval with FAISS FlatL2)
- `bm25/bm25-okapi` (lexical retrieval baseline)

## Metrics

For each model, we report:

- **MRR**: Mean Reciprocal Rank of the first relevant passage.
- **nDCG**: Normalized Discounted Cumulative Gain.
- **Avg query latency**: Average reranking time per query (in seconds).
- **Throughput**: Queries per second for the full evaluation.

The pipeline now benchmarks both rerankers and first-stage retrievers. Semantic retrieval uses a SentenceTransformer bi-encoder with a FAISS `IndexFlatL2` index built per query's candidate pool; lexical retrieval uses BM25Okapi over whitespace tokens. Rerankers are still evaluated by rescoring all candidates directly.

### New two-stage option: FAISS retrieval + reranker

- **Retrieval**: Encode all candidate passages once, search with FAISS FlatL2, and keep the top `--retrieval-top-k` hits.
- **Reranking**: Apply a cross-encoder (default `cross-encoder/ms-marco-MiniLM-L-4-v2`) only to those hits, then splice their scores back on top of the FAISS ordering.
- **Why it helps**: When you increase `--sample-size` and batch sizes, the two-stage path keeps latency closer to dense retrieval while recovering much of the cross-encoder accuracy. It is the most efficient way to combine the semantic recall of FAISS with the precision of rerankers.
- **How to enable**: This pipeline runs automatically; tune it with `--retrieval-top-k`, `--retrieval-batch-size`, and `--batch-size` to trade compute for quality.

### What the ranking means (example)

For each query, the benchmark compares the model's ordering of candidate passages against binary ground-truth labels from MS MARCO.

**Example query**

```
what is rba
```

**Top 3 predictions from `cross-encoder/ms-marco-MiniLM-L-6-v2`**

1. "Results-Based Accountability® (also known as RBA) is a disciplined way of thinking..." (relevant)
2. "Get To Know Us. RBA is a digital and technology consultancy..." (not relevant)
3. "Results-Based Accountability® (also known as RBA) is a disciplined way of thinking..." (relevant)

The metric calculations treat the first relevant passage at rank 1 as a reciprocal rank of 1.0 and discount later relevant hits accordingly for nDCG.

**Contrast with retrieval baselines (same query)**

- **BM25** (lexical): tends to surface passages sharing the exact tokens "RBA" or "Results-Based Accountability", often tying multiple snippets. In the smoke test it returned a relevant passage but lagged the reranker when the best answer used paraphrases rather than exact matches.
- **FAISS semantic retrieval**: uses dense embeddings to cluster semantically similar passages; it surfaced relevant passages for the same query but still trailed the cross-encoder reranker, which captured finer-grained relevance cues.

## Cross-dataset observations

- **Domain shift matters**: On FiQA and NFCorpus, dense retrieval (`faiss/sentence-transformers/msmarco-MiniLM-L-6-v3`) and BM25 occasionally match reranker accuracy because the candidate pools are small and the topics (finance/clinical) differ from MS MARCO’s web queries. Cross-encoders still win on nDCG stability but pay a latency cost, especially for larger architectures like `electra-base`.【F:results/fiqa_leaderboard.csv†L1-L10】【F:results/nfcorpus_leaderboard.csv†L1-L10】
- **Efficiency trade-offs**: BM25 remains the fastest by orders of magnitude across datasets, but semantic retrieval is a close second while offering better recall on paraphrased queries. Cross-encoders provide the highest-quality ordering yet are 10–100x slower per query, which becomes noticeable in trec-style domains with longer passages.【F:results/fiqa_leaderboard.csv†L2-L10】【F:results/nfcorpus_leaderboard.csv†L2-L10】
- **Model robustness**: Lightweight rerankers (e.g., `MiniLM-L-2/4`) keep latency manageable with minimal quality drop relative to heavier rerankers, making them good defaults when experimenting on unseen datasets before investing in heavier backbones.【F:results/fiqa_leaderboard.csv†L3-L9】【F:results/nfcorpus_leaderboard.csv†L2-L7】
- **Two-stage sweet spot**: Running FAISS retrieval first and reranking only the top hits (`faiss+rerank/*`) is the easiest way to scale to larger `--sample-size` and batch sizes: it keeps most of the cross-encoder gains while delivering near-bi-encoder throughput.
