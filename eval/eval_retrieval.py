"""Evidence retrieval on BEIR SciFact (5,183 abstracts, 300 test claims).

Configurations: BM25, dense (nomic-embed-text via Ollama), hybrid (RRF),
hybrid + cross-encoder re-ranking. Metrics: nDCG@10, Recall@10/100, MRR@10.

    python eval/eval_retrieval.py [--no-dense] [--no-rerank]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from benchmarks import load_beir  # noqa: E402
from vera.dense import DenseIndex, OllamaEmbedder  # noqa: E402
from vera.models import Document  # noqa: E402
from vera.retrieval import CrossEncoderReranker, HybridRetriever  # noqa: E402

CACHE = ROOT / "eval" / "cache"
RESULTS = ROOT / "eval" / "results"


def ndcg_at_k(ranked: list[str], rel: dict[str, int], k: int = 10) -> float:
    dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def recall_at_k(ranked: list[str], rel: dict[str, int], k: int) -> float:
    relevant = {d for d, r in rel.items() if r > 0}
    return len(relevant & set(ranked[:k])) / len(relevant) if relevant else 0.0


def mrr_at_k(ranked: list[str], rel: dict[str, int], k: int = 10) -> float:
    for i, d in enumerate(ranked[:k]):
        if rel.get(d, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def evaluate(name: str, retriever: HybridRetriever, queries: dict, qrels: dict, **kw) -> dict:
    t = time.perf_counter()
    scores = {"ndcg@10": [], "recall@10": [], "recall@100": [], "mrr@10": []}
    for qid, text in queries.items():
        ranked = [d for d, _ in retriever.search(text, k=100, **kw)]
        rel = qrels[qid]
        scores["ndcg@10"].append(ndcg_at_k(ranked, rel))
        scores["recall@10"].append(recall_at_k(ranked, rel, 10))
        scores["recall@100"].append(recall_at_k(ranked, rel, 100))
        scores["mrr@10"].append(mrr_at_k(ranked, rel))
    row = {"config": name, **{k: round(float(np.mean(v)), 4) for k, v in scores.items()},
           "ms_per_query": round(1000 * (time.perf_counter() - t) / len(queries), 1)}
    print(json.dumps(row), flush=True)
    return row


def dense_index(corpus: dict[str, dict], docs: list[Document]) -> DenseIndex:
    embedder = OllamaEmbedder("nomic-embed-text")
    index = DenseIndex(embedder)
    cache = CACHE / "scifact-nomic.npy"
    ids = [d.id for d in docs]
    if cache.exists():
        index.set_vectors(ids, np.load(cache))
    else:
        t = time.perf_counter()
        vectors = embedder.embed_documents([d.full_text for d in docs])
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(cache, vectors)
        index.set_vectors(ids, vectors)
        print(f"embedded {len(docs)} abstracts in {time.perf_counter() - t:.0f}s", flush=True)
    return index


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-dense", action="store_true")
    parser.add_argument("--no-rerank", action="store_true")
    args = parser.parse_args()

    corpus, queries, qrels = load_beir()
    docs = [Document(id=i, source_id="scifact", title=row.get("title", ""), text=row["text"])
            for i, row in corpus.items()]
    print(f"corpus {len(docs)} abstracts, {len(queries)} test claims", flush=True)

    retriever = HybridRetriever()
    retriever.add(docs, embed=False)
    rows = [evaluate("BM25", retriever, queries, qrels)]

    if not args.no_dense:
        dense = dense_index(corpus, docs)
        only_dense = HybridRetriever(dense=dense)
        only_dense.docs = retriever.docs
        only_dense.bm25.search = lambda *a, **k: []  # dense ranking alone
        rows.append(evaluate("Dense (nomic-embed-text)", only_dense, queries, qrels))
        retriever.dense = dense
        rows.append(evaluate("Hybrid BM25 + dense (RRF)", retriever, queries, qrels))

    if not args.no_rerank:
        retriever.reranker = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
        name = "Hybrid + cross-encoder rerank" if retriever.dense else "BM25 + cross-encoder rerank"
        rows.append(evaluate(name, retriever, queries, qrels, rerank_top=50))

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "retrieval_scifact.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
