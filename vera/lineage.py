"""Source lineage and independence.

Two documents are *not* independent when they are near-duplicates (same wire
copy) or when their publishers share an owner. Independence groups are the
transitive closure of both relations, kept in a union-find structure that is
updated at ingest time, so a group id never depends on query order.
"""

from __future__ import annotations

from .models import Document, Source


class Lineage:
    def __init__(self, sources: dict[str, Source]):
        self.sources = sources
        self.parent: dict[str, str] = {}

    def _find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def _union(self, a: str, b: str) -> None:
        ra, rb = self._find(a), self._find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)

    def owner_key(self, source_id: str) -> str:
        source = self.sources.get(source_id)
        return "owner:" + ((source.owner or source.id) if source else source_id)

    def register(self, doc: Document, duplicates: list[str] = ()) -> None:
        """Record who published `doc` and which documents it copies."""
        self._union(f"doc:{doc.id}", self.owner_key(doc.source_id))
        for other in duplicates:
            self._union(f"doc:{doc.id}", f"doc:{other}")

    def group(self, doc_id: str) -> str:
        return self._find(f"doc:{doc_id}")

    def authority(self, source_id: str) -> float:
        source = self.sources.get(source_id)
        return source.authority if source else 0.5
