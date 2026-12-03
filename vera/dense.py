"""Dense retrieval: an embedder plus a cosine-similarity index."""

from __future__ import annotations

from typing import Protocol

import zlib

import numpy as np
import requests


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class OllamaEmbedder:
    """nomic-embed-text (or another embedding model) served by a local Ollama."""

    def __init__(self, model: str = "nomic-embed-text", url: str = "http://127.0.0.1:11434",
                 batch: int = 32, max_chars: int = 6000):
        self.name = f"ollama:{model}"
        self.model, self.url, self.batch, self.max_chars = model, url, batch, max_chars
        nomic = "nomic" in model
        self.doc_prefix = "search_document: " if nomic else ""
        self.query_prefix = "search_query: " if nomic else ""

    def _embed(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), self.batch):
            chunk = [t[: self.max_chars] for t in texts[i:i + self.batch]]
            response = requests.post(f"{self.url}/api/embed",
                                     json={"model": self.model, "input": chunk}, timeout=600)
            response.raise_for_status()
            out.extend(response.json()["embeddings"])
        return np.asarray(out, dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed([self.doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([self.query_prefix + text])[0]


class HashingEmbedder:
    """Deterministic bag-of-words hashing embedder: no model, used in tests."""

    name = "hashing"

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _one(self, text: str) -> np.ndarray:
        from .text import tokenize
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in tokenize(text):
            vec[zlib.crc32(token.encode()) % self.dim] += 1.0
        return vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._one(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._one(text)


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)


class DenseIndex:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.doc_ids: list[str] = []
        self.matrix = np.zeros((0, 0), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.doc_ids)

    def add_many(self, items: list[tuple[str, str]]) -> None:
        if not items:
            return
        vectors = _normalise(self.embedder.embed_documents([text for _, text in items]))
        self.matrix = vectors if not len(self.doc_ids) else np.vstack([self.matrix, vectors])
        self.doc_ids.extend(doc_id for doc_id, _ in items)

    def set_vectors(self, doc_ids: list[str], vectors: np.ndarray) -> None:
        """Load precomputed document vectors (for example from an eval cache)."""
        self.doc_ids = list(doc_ids)
        self.matrix = _normalise(vectors.astype(np.float32))

    def search(self, query: str, k: int = 100, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        if not self.doc_ids:
            return []
        q = _normalise(self.embedder.embed_query(query)[None, :])[0]
        scores = self.matrix @ q
        order = np.argsort(-scores)
        out = []
        for index in order:
            doc_id = self.doc_ids[index]
            if allowed is None or doc_id in allowed:
                out.append((doc_id, float(scores[index])))
                if len(out) == k:
                    break
        return out
