import numpy as np
import pytest

from vera.dedup import DuplicateIndex, MinHasher, jaccard
from vera.text import shingles, split_sentences, tokenize


def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("The Metro-line is NOT ready, it's late!") == ["metro-line", "ready", "it's", "late"]
    assert "the" in tokenize("The cat", drop_stopwords=False)


@pytest.mark.parametrize("text, expected", [
    ("One. Two! Three?", ["One.", "Two!", "Three?"]),
    ("Prices rose 3.5 percent. Analysts, e.g. Smith et al. agreed.",
     ["Prices rose 3.5 percent.", "Analysts, e.g. Smith et al. agreed."]),
    ("  spaced   out \n text  ", ["spaced out text"]),
    ("", []),
])
def test_split_sentences(text, expected):
    assert split_sentences(text) == expected


def test_shingles_short_and_long():
    assert shingles("a b", k=5) == {"a b"}
    assert len(shingles("one two three four five six", k=5)) == 2
    assert shingles("", k=5) == set()


def test_minhash_estimates_jaccard():
    hasher = MinHasher(num_perm=256)
    a = {f"w{i}" for i in range(100)}
    b = {f"w{i}" for i in range(50, 150)}  # true Jaccard = 50/150
    estimate = float(np.mean(hasher.signature(a) == hasher.signature(b)))
    assert abs(estimate - jaccard(a, b)) < 0.1


def test_minhash_identical_and_empty():
    hasher = MinHasher()
    s = {"x", "y"}
    assert (hasher.signature(s) == hasher.signature(set(s))).all()
    assert hasher.signature(set()).shape == (128,)


def test_duplicate_index_clusters_wire_copies(documents):
    index = DuplicateIndex()
    found = {doc.id: index.add(doc.id, doc.full_text) for doc in documents}
    assert found["d2"] == ["d1"]
    assert found["d3"] == [] and found["d4"] == []
    assert index.cluster_of("d2") == index.cluster_of("d1")
    assert index.cluster_of("d4") == "d4"
    clusters = index.clusters()
    assert sorted(len(v) for v in clusters.values()) == [1, 1, 1, 2]


def test_duplicate_index_transitive():
    base = " ".join(f"word{i}" for i in range(60))
    index = DuplicateIndex(threshold=0.6)
    index.add("a", base)
    index.add("b", base + " extra tail words here")
    index.add("c", base + " extra tail words here and more")
    assert index.cluster_of("a") == index.cluster_of("b") == index.cluster_of("c")
