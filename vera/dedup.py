"""Near-duplicate and syndication detection with MinHash + LSH.

Copies of the same wire story (edited headlines, trimmed paragraphs) end up in
one cluster, so they count as one source of evidence, not many.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict

import numpy as np

from .text import shingles

_PRIME = (1 << 31) - 1  # Mersenne prime; a*x + b < 2**64 for x < 2**32


def _hash32(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=4).digest(), "little")


class MinHasher:
    """MinHash with h(x) = (a*x + b) mod p, p = 2**31 - 1.

    a, b < p and x < 2**32 keep a*x + b below 2**64, so the whole signature is
    one vectorised numpy op. (A modulus close to the product range, such as
    2**61 - 1, leaves h nearly monotone in x and ruins the estimate.)"""

    def __init__(self, num_perm: int = 128, seed: int = 7):
        rng = np.random.default_rng(seed)
        self.num_perm = num_perm
        self.a = rng.integers(1, _PRIME, size=(num_perm, 1), dtype=np.uint64)
        self.b = rng.integers(0, _PRIME, size=(num_perm, 1), dtype=np.uint64)

    def signature(self, features: set[str]) -> np.ndarray:
        if not features:
            return np.full(self.num_perm, np.iinfo(np.uint64).max, dtype=np.uint64)
        hashes = np.fromiter((_hash32(f) for f in features), dtype=np.uint64)[None, :]
        return ((self.a * hashes + self.b) % np.uint64(_PRIME)).min(axis=1)


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


class DuplicateIndex:
    """LSH index; candidate pairs are confirmed with exact Jaccard."""

    def __init__(self, threshold: float = 0.2, num_perm: int = 128, bands: int = 64, k: int = 2):
        # Defaults chosen on the dev split of eval/eval_dedup.py (word bigrams,
        # 64 bands x 2 rows); exact Jaccard confirms every LSH candidate.
        assert num_perm % bands == 0
        self.threshold = threshold
        self.bands = bands
        self.rows = num_perm // bands
        self.k = k
        self.hasher = MinHasher(num_perm)
        self.buckets: dict[tuple[int, bytes], list[str]] = defaultdict(list)
        self.features: dict[str, set[str]] = {}
        self.parent: dict[str, str] = {}

    # union-find ---------------------------------------------------------
    def _find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def _union(self, x: str, y: str) -> None:
        rx, ry = self._find(x), self._find(y)
        if rx != ry:
            self.parent[max(rx, ry)] = min(rx, ry)

    # API -----------------------------------------------------------------
    def add(self, doc_id: str, text: str) -> list[str]:
        """Index a document; return the ids it was found to duplicate."""
        feats = shingles(text, self.k)
        sig = self.hasher.signature(feats)
        self.features[doc_id] = feats
        self.parent.setdefault(doc_id, doc_id)
        candidates: set[str] = set()
        for band in range(self.bands):
            key = (band, sig[band * self.rows:(band + 1) * self.rows].tobytes())
            candidates.update(self.buckets[key])
            self.buckets[key].append(doc_id)
        matches = [c for c in candidates if jaccard(feats, self.features[c]) >= self.threshold]
        for other in matches:
            self._union(doc_id, other)
        return sorted(matches)

    def cluster_of(self, doc_id: str) -> str:
        return self._find(doc_id)

    def clusters(self) -> dict[str, list[str]]:
        groups: dict[str, list[str]] = defaultdict(list)
        for doc_id in self.parent:
            groups[self._find(doc_id)].append(doc_id)
        return dict(groups)
