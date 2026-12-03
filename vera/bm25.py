"""Okapi BM25 over an inverted index."""

from __future__ import annotations

import math
from collections import Counter, defaultdict

from .text import tokenize


class BM25:
    def __init__(self, k1: float = 0.9, b: float = 0.4):
        # k1/b defaults follow the Anserini/Pyserini BEIR settings.
        self.k1, self.b = k1, b
        self.doc_ids: list[str] = []
        self.doc_len: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._avgdl = 0.0

    def __len__(self) -> int:
        return len(self.doc_ids)

    def add(self, doc_id: str, text: str) -> None:
        index = len(self.doc_ids)
        tokens = tokenize(text)
        self.doc_ids.append(doc_id)
        self.doc_len.append(len(tokens))
        for term, tf in Counter(tokens).items():
            self.postings[term].append((index, tf))
        self._avgdl = sum(self.doc_len) / len(self.doc_len)

    def idf(self, term: str) -> float:
        n = len(self.postings.get(term, ()))
        return math.log(1 + (len(self.doc_ids) - n + 0.5) / (n + 0.5))

    def search(self, query: str, k: int = 100, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = self.idf(term)
            for index, tf in postings:
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[index] / self._avgdl)
                scores[index] += idf * tf * (self.k1 + 1) / (tf + norm)
        ranked = sorted(scores.items(), key=lambda item: -item[1])
        out = []
        for index, score in ranked:
            doc_id = self.doc_ids[index]
            if allowed is None or doc_id in allowed:
                out.append((doc_id, score))
                if len(out) == k:
                    break
        return out
