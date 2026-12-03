from datetime import datetime

import numpy as np
import pytest

from vera.bm25 import BM25
from vera.dense import DenseIndex, HashingEmbedder
from vera.retrieval import Filters, HybridRetriever, rrf


def test_bm25_ranks_matching_document_first(documents):
    index = BM25()
    for doc in documents:
        index.add(doc.id, doc.full_text)
    results = index.search("heavy rain thursday")
    assert results[0][0] == "d4"
    assert all(score > 0 for _, score in results)


def test_bm25_unknown_terms_and_allowed(documents):
    index = BM25()
    for doc in documents:
        index.add(doc.id, doc.full_text)
    assert index.search("zzzz qqqq") == []
    assert [d for d, _ in index.search("metro", allowed={"d3"})] == ["d3"]
    assert len(index.search("metro", k=2)) == 2


def test_bm25_idf_rare_terms_weigh_more(documents):
    index = BM25()
    for doc in documents:
        index.add(doc.id, doc.full_text)
    assert index.idf("rain") > index.idf("metro")


def test_rrf_fuses_and_weights():
    a = [("x", 9.0), ("y", 5.0), ("z", 1.0)]
    b = [("y", 0.9), ("z", 0.8)]
    fused = rrf([a, b])
    assert fused[0][0] == "y"
    assert {d for d, _ in fused} == {"x", "y", "z"}
    assert rrf([a, b], weights=[10, 0])[0][0] == "x"


def test_dense_index_cosine(documents):
    index = DenseIndex(HashingEmbedder())
    index.add_many([(d.id, d.full_text) for d in documents])
    assert index.search("heavy rain expected thursday", k=1)[0][0] == "d4"
    assert index.search("rain", allowed={"d1"})[0][0] == "d1"
    assert DenseIndex(HashingEmbedder()).search("x") == []


def test_dense_set_vectors():
    index = DenseIndex(HashingEmbedder(dim=4))
    index.set_vectors(["a", "b"], np.array([[1, 0, 0, 0], [0, 3, 0, 0]], dtype=np.float32))
    assert np.allclose(np.linalg.norm(index.matrix, axis=1), 1)


@pytest.mark.parametrize("filters, expected", [
    (Filters(sources={"blog"}), {"d3"}),
    (Filters(published_before=datetime(2026, 3, 2)), {"d1", "d3"}),
    (Filters(published_after=datetime(2026, 3, 4)), {"d4", "d5"}),
    (Filters(entities={"city council"}), {"d1", "d2", "d5"}),
])
def test_filters(documents, filters, expected):
    assert {d.id for d in documents if filters.allows(d)} == expected


def test_filters_empty_and_missing_date(documents):
    assert Filters().empty
    doc = documents[0]
    doc.published = None
    assert not Filters(published_after=datetime(2000, 1, 1)).allows(doc)


class ReverseReranker:
    name = "reverse"

    def score(self, query, passages):
        return [-len(p) for p in passages]  # prefers the shortest passage


def test_hybrid_search_with_filters_and_reranker(documents):
    retriever = HybridRetriever(dense=DenseIndex(HashingEmbedder()))
    retriever.add(documents)
    top = retriever.search("metro line budget approved", k=3)
    assert top[0][0] in {"d1", "d2", "d5"}
    filtered = retriever.search("metro line budget", k=5, filters=Filters(sources={"blog", "gazette"}))
    assert {d for d, _ in filtered} <= {"d3", "d4"}
    retriever.reranker = ReverseReranker()
    reranked = retriever.search("metro", k=5)
    lengths = [len(retriever.docs[d].full_text) for d, _ in reranked]
    assert lengths == sorted(lengths)


def test_hybrid_bm25_only(documents):
    retriever = HybridRetriever()
    retriever.add(documents)
    assert retriever.search("rain")[0][0] == "d4"
