import argparse
import math
import time
from itertools import islice
from pathlib import Path
from typing import Iterable, List

import faiss
import numpy as np
import pandas as pd
from datasets import load_dataset
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer


def load_msmarco_pool(sample_size: int = 50, hf_token: str | None = None) -> List[dict]:
    """Load a small eval pool from the MS MARCO v1.1 passage dataset."""

    streaming_ds = load_dataset(
        "microsoft/ms_marco", "v1.1", split="train", streaming=True, token=hf_token
    )
    eval_items = []

    for item in islice(streaming_ds, sample_size):
        passages = list(item["passages"]["passage_text"])
        labels = [int(v) for v in item["passages"]["is_selected"]]
        eval_items.append(
            {
                "query": item["query"],
                "passages": passages,
                "labels": labels,
                "answers": item["answers"],
            }
        )

    return eval_items


def load_mteb_pool(
    dataset: str, sample_size: int = 50, negatives_per_query: int = 40, hf_token: str | None = None
) -> List[dict]:
    """Create query-passage pools for MTEB retrieval datasets (e.g., FiQA, TREC-COVID).

    The MTEB datasets expose queries, corpus entries, and qrels separately. We
    build candidate lists by keeping all relevant passages for each query and
    sampling a small set of non-relevant negatives from the corpus to keep the
    evaluation light-weight.
    """

    rng = np.random.default_rng(42)
    base = f"mteb/{dataset}"

    qrels = load_dataset(base, split="test", token=hf_token)
    queries_ds = load_dataset(base, "queries", split="queries", token=hf_token)
    corpus_ds = load_dataset(base, "corpus", split="corpus", token=hf_token)

    query_text = {row["_id"]: row["text"] for row in queries_ds}
    corpus = {
        row["_id"]: f"{row.get('title', '')} {row.get('text', '')}".strip()
        for row in corpus_ds
    }

    rels = {}
    for row in qrels:
        if row["score"] > 0:
            rels.setdefault(row["query-id"], []).append(row["corpus-id"])

    eval_items: List[dict] = []
    for qid, rel_ids in islice(rels.items(), sample_size):
        if qid not in query_text:
            continue

        positives = [corpus[cid] for cid in rel_ids if cid in corpus]
        if not positives:
            continue

        neg_candidates = [cid for cid in corpus.keys() if cid not in rel_ids]
        neg_ids = (
            rng.choice(neg_candidates, size=min(negatives_per_query, len(neg_candidates)), replace=False)
            .tolist()
        )
        neg_passages = [corpus[cid] for cid in neg_ids if cid in corpus]
        passages = positives + neg_passages
        labels = [1] * len(positives) + [0] * len(neg_passages)

        eval_items.append({"query": query_text[qid], "passages": passages, "labels": labels})

    return eval_items


def load_eval_pool(dataset: str = "msmarco", sample_size: int = 50, hf_token: str | None = None) -> List[dict]:
    if dataset == "msmarco":
        return load_msmarco_pool(sample_size=sample_size, hf_token=hf_token)
    if dataset in {"fiqa", "trec-covid", "nfcorpus"}:
        return load_mteb_pool(dataset, sample_size=sample_size, hf_token=hf_token)

    raise ValueError(f"Unsupported dataset: {dataset}")


def mrr_at_k(scores: List[float], labels: List[int], k: int = 10) -> float:
    ranked = sorted(zip(scores, labels), key=lambda x: x[0], reverse=True)[:k]
    for rank, (_, label) in enumerate(ranked, start=1):
        if label:
            return 1.0 / rank
    return 0.0


def dcg_at_k(scores: List[float], labels: List[int], k: int = 10) -> float:
    ranked = sorted(zip(scores, labels), key=lambda x: x[0], reverse=True)[:k]
    return sum(label / math.log2(idx + 2) for idx, (_, label) in enumerate(ranked))


def ndcg_at_k(scores: List[float], labels: List[int], k: int = 10) -> float:
    ideal = sorted(labels, reverse=True)[:k]
    ideal_dcg = sum(label / math.log2(idx + 2) for idx, label in enumerate(ideal))
    if ideal_dcg == 0:
        return 0.0

    return dcg_at_k(scores, labels, k) / ideal_dcg


def evaluate_model(model_name: str, eval_items: Iterable[dict], batch_size: int = 16):
    model = CrossEncoder(model_name, max_length=512)
    mrr_total = 0.0
    ndcg_total = 0.0
    latency_total = 0.0

    start = time.perf_counter()
    for item in eval_items:
        pairs = [(item["query"], passage) for passage in item["passages"]]
        t0 = time.perf_counter()
        scores = model.predict(pairs, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=False)
        latency_total += time.perf_counter() - t0

        mrr_total += mrr_at_k(scores.tolist(), item["labels"], k=len(item["passages"]))
        ndcg_total += ndcg_at_k(scores.tolist(), item["labels"], k=len(item["passages"]))

    total_time = time.perf_counter() - start
    count = len(eval_items)

    return {
        "model": model_name,
        "mrr": mrr_total / count,
        "ndcg": ndcg_total / count,
        "avg_query_latency": latency_total / count,
        "throughput_qps": count / total_time,
    }


def evaluate_embedding_retrieval(
    model_name: str, eval_items: Iterable[dict], batch_size: int = 32
):
    encoder = SentenceTransformer(model_name)
    mrr_total = 0.0
    ndcg_total = 0.0
    latency_total = 0.0

    start = time.perf_counter()
    for item in eval_items:
        passages = item["passages"]
        t0 = time.perf_counter()
        passage_embeddings = np.asarray(
            encoder.encode(
                passages,
                batch_size=batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )

        dim = passage_embeddings.shape[1]
        index = faiss.IndexFlatL2(dim)
        index.add(passage_embeddings)

        query_embedding = np.asarray(
            encoder.encode(
                [item["query"]],
                batch_size=1,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )

        distances, _ = index.search(np.asarray(query_embedding, dtype=np.float32), len(passages))
        scores = (-distances[0]).tolist()
        latency_total += time.perf_counter() - t0

        mrr_total += mrr_at_k(scores, item["labels"], k=len(passages))
        ndcg_total += ndcg_at_k(scores, item["labels"], k=len(passages))

    total_time = time.perf_counter() - start
    count = len(eval_items)

    return {
        "model": f"faiss/{model_name}",
        "mrr": mrr_total / count,
        "ndcg": ndcg_total / count,
        "avg_query_latency": latency_total / count,
        "throughput_qps": count / total_time,
    }


def evaluate_bm25(eval_items: Iterable[dict]):
    mrr_total = 0.0
    ndcg_total = 0.0
    latency_total = 0.0
    start = time.perf_counter()

    def tokenize(text: str) -> List[str]:
        return text.lower().split()

    for item in eval_items:
        t0 = time.perf_counter()
        tokenized_passages = [tokenize(p) for p in item["passages"]]
        bm25 = BM25Okapi(tokenized_passages)
        scores = bm25.get_scores(tokenize(item["query"])).tolist()
        latency_total += time.perf_counter() - t0

        mrr_total += mrr_at_k(scores, item["labels"], k=len(item["passages"]))
        ndcg_total += ndcg_at_k(scores, item["labels"], k=len(item["passages"]))

    total_time = time.perf_counter() - start
    count = len(eval_items)
    return {
        "model": "bm25/bm25-okapi",
        "mrr": mrr_total / count,
        "ndcg": ndcg_total / count,
        "avg_query_latency": latency_total / count,
        "throughput_qps": count / total_time,
    }


def evaluate_retrieval_then_reranker(
    embedding_model: str,
    reranker_model: str,
    eval_items: Iterable[dict],
    retrieval_batch_size: int = 32,
    reranker_batch_size: int = 16,
    top_k: int = 20,
):
    encoder = SentenceTransformer(embedding_model)
    reranker = CrossEncoder(reranker_model, max_length=512)

    mrr_total = 0.0
    ndcg_total = 0.0
    latency_total = 0.0

    start = time.perf_counter()
    for item in eval_items:
        passages = item["passages"]
        t0 = time.perf_counter()

        passage_embeddings = np.asarray(
            encoder.encode(
                passages,
                batch_size=retrieval_batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )

        dim = passage_embeddings.shape[1]
        index = faiss.IndexFlatL2(dim)
        index.add(passage_embeddings)

        query_embedding = np.asarray(
            encoder.encode(
                [item["query"]],
                batch_size=1,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )

        distances_all, indices_all = index.search(np.asarray(query_embedding, dtype=np.float32), len(passages))
        retrieval_scores = (-distances_all[0]).tolist()
        top_indices = indices_all[0][: min(top_k, len(passages))]

        rerank_pairs = [(item["query"], passages[idx]) for idx in top_indices]
        rerank_scores = reranker.predict(
            rerank_pairs, batch_size=reranker_batch_size, convert_to_numpy=True, show_progress_bar=False
        ).tolist()

        scores = retrieval_scores[:]
        offset = max(retrieval_scores) + 1.0 if retrieval_scores else 0.0
        for passage_idx, rerank_score in zip(top_indices, rerank_scores):
            scores[passage_idx] = offset + float(rerank_score)

        latency_total += time.perf_counter() - t0

        mrr_total += mrr_at_k(scores, item["labels"], k=len(passages))
        ndcg_total += ndcg_at_k(scores, item["labels"], k=len(passages))

    total_time = time.perf_counter() - start
    count = len(eval_items)

    return {
        "model": f"faiss+rerank/{embedding_model}->{reranker_model}",
        "mrr": mrr_total / count,
        "ndcg": ndcg_total / count,
        "avg_query_latency": latency_total / count,
        "throughput_qps": count / total_time,
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark rerankers on passage ranking datasets.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="msmarco",
        choices=["msmarco", "fiqa", "trec-covid", "nfcorpus"],
        help="Dataset to sample. msmarco=MS MARCO v1.1, fiqa=FiQA-2018, trec-covid=TREC-COVID, nfcorpus=MEDLINE clinical queries.",
    )
    parser.add_argument("--sample-size", type=int, default=100, help="Number of queries to evaluate.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for the cross-encoder.")
    parser.add_argument("--retrieval-batch-size", type=int, default=64, help="Batch size for embedding encoders.")
    parser.add_argument("--retrieval-top-k", type=int, default=20, help="How many retrieved passages to rerank in two-stage mode.")
    parser.add_argument("--hf-token", type=str, default=None, help="Hugging Face token for gated datasets (optional).")
    parser.add_argument("--output", type=str, default="results/leaderboard.csv", help="Where to store the leaderboard.")
    args = parser.parse_args()

    eval_items = load_eval_pool(dataset=args.dataset, sample_size=args.sample_size, hf_token=args.hf_token)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    model_names = [
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "cross-encoder/ms-marco-MiniLM-L-12-v2",
        "cross-encoder/ms-marco-MiniLM-L-2-v2",
        "cross-encoder/ms-marco-electra-base",
        "cross-encoder/ms-marco-MiniLM-L-4-v2",
        "jinaai/jina-reranker-v1-turbo-en",
        "tomaarsen/reranker-msmarco-v1.1-ModernBERT-base-bce",
    ]

    embedding_models = ["sentence-transformers/msmarco-MiniLM-L-6-v3"]

    two_stage_pipelines = [
        (
            embedding_models[0],
            "cross-encoder/ms-marco-MiniLM-L-4-v2",
        )
    ]

    records = []
    for name in model_names:
        print(f"\nEvaluating {name}...")
        try:
            result = evaluate_model(name, eval_items, batch_size=args.batch_size)
            result["dataset"] = args.dataset
            print(result)
            records.append(result)
        except Exception as exc:  # noqa: BLE001
            print(f"Skipping {name} due to error: {exc}")
            records.append({"model": name, "dataset": args.dataset, "error": str(exc)})

    for name in embedding_models:
        print(f"\nEvaluating FAISS retrieval with {name}...")
        try:
            result = evaluate_embedding_retrieval(name, eval_items, batch_size=args.retrieval_batch_size)
            result["dataset"] = args.dataset
            print(result)
            records.append(result)
        except Exception as exc:  # noqa: BLE001
            print(f"Skipping FAISS retrieval {name} due to error: {exc}")
            records.append({"model": f"faiss/{name}", "dataset": args.dataset, "error": str(exc)})

    for embedding_model, reranker_model in two_stage_pipelines:
        print(f"\nEvaluating FAISS retrieval + reranker ({embedding_model} -> {reranker_model})...")
        try:
            result = evaluate_retrieval_then_reranker(
                embedding_model,
                reranker_model,
                eval_items,
                retrieval_batch_size=args.retrieval_batch_size,
                reranker_batch_size=args.batch_size,
                top_k=args.retrieval_top_k,
            )
            result["dataset"] = args.dataset
            print(result)
            records.append(result)
        except Exception as exc:  # noqa: BLE001
            print(f"Skipping FAISS+rerank {embedding_model}->{reranker_model} due to error: {exc}")
            records.append({
                "model": f"faiss+rerank/{embedding_model}->{reranker_model}",
                "dataset": args.dataset,
                "error": str(exc),
            })

    print("\nEvaluating BM25 baseline...")
    try:
        result = evaluate_bm25(eval_items)
        result["dataset"] = args.dataset
        print(result)
        records.append(result)
    except Exception as exc:  # noqa: BLE001
        print(f"Skipping BM25 due to error: {exc}")
        records.append({"model": "bm25/bm25-okapi", "dataset": args.dataset, "error": str(exc)})

    leaderboard = pd.DataFrame(records)
    leaderboard = leaderboard.sort_values(by=["mrr"], ascending=False, na_position="last")
    leaderboard.to_csv(args.output, index=False)
    print(f"\nLeaderboard saved to {args.output}")
    print(leaderboard)


if __name__ == "__main__":
    main()
