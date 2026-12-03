"""Hybrid evidence retrieval.

BM25 and dense rankings are fused with Reciprocal Rank Fusion, restricted by
metadata filters (source, date window, entities), and optionally re-ranked by
a cross-encoder.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from .bm25 import BM25
from .dense import DenseIndex
from .models import Document


def rrf(rankings: list[list[tuple[str, float]]], k: int = 60,
        weights: list[float] | None = None) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: score(d) = sum_i w_i / (k + rank_i(d))."""
    weights = weights or [1.0] * len(rankings)
    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights):
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda item: -item[1])


@dataclass
class Filters:
    sources: set[str] | None = None
    published_after: datetime | None = None
    published_before: datetime | None = None  # "as of" date: ignore later reporting
    entities: set[str] | None = None  # document must mention all of them

    def allows(self, doc: Document) -> bool:
        if self.sources is not None and doc.source_id not in self.sources:
            return False
        if self.published_after and (doc.published is None or doc.published < self.published_after):
            return False
        if self.published_before and (doc.published is None or doc.published > self.published_before):
            return False
        if self.entities:
            have = {e.lower() for e in doc.entities}
            if not {e.lower() for e in self.entities} <= have:
                return False
        return True

    @property
    def empty(self) -> bool:
        return not (self.sources or self.published_after or self.published_before or self.entities)


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", device: str | None = None,
                 max_length: int = 512):
        from sentence_transformers import CrossEncoder
        self.name = model
        self.model = CrossEncoder(model, device=device, max_length=max_length)

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        return [float(s) for s in self.model.predict([(query, p) for p in passages], batch_size=32)]


class HybridRetriever:
    def __init__(self, dense: DenseIndex | None = None, reranker: Reranker | None = None,
                 rrf_k: int = 60, weights: tuple[float, float] = (1.0, 1.0)):
        self.bm25 = BM25()
        self.dense = dense
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.weights = list(weights)
        self.docs: dict[str, Document] = {}

    def add(self, docs: list[Document], embed: bool = True) -> None:
        for doc in docs:
            self.docs[doc.id] = doc
            self.bm25.add(doc.id, doc.full_text)
        if self.dense is not None and embed:
            self.dense.add_many([(doc.id, doc.full_text) for doc in docs])

    def search(self, query: str, k: int = 10, filters: Filters | None = None,
               candidates: int = 100, rerank_top: int = 50) -> list[tuple[str, float]]:
        allowed = None
        if filters is not None and not filters.empty:
            allowed = {doc_id for doc_id, doc in self.docs.items() if filters.allows(doc)}
        lexical = self.bm25.search(query, candidates, allowed)
        if self.dense is not None and len(self.dense):
            semantic = self.dense.search(query, candidates, allowed)
            fused = rrf([lexical, semantic], self.rrf_k, self.weights)
        else:
            fused = lexical
        if self.reranker is not None and fused:
            head = fused[:rerank_top]
            scores = self.reranker.score(query, [self.docs[d].full_text for d, _ in head])
            head = sorted(zip((d for d, _ in head), scores), key=lambda item: -item[1])
            fused = head + fused[rerank_top:]
        return fused[:k]
