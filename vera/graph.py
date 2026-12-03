"""Provenance knowledge graph: Source -> Document -> Claim <- Evidence."""

from __future__ import annotations

import hashlib

import networkx as nx

from .models import Document, Label, Source, Verdict


class EvidenceGraph:
    def __init__(self):
        self.g = nx.MultiDiGraph()

    def add_source(self, source: Source) -> None:
        self.g.add_node(f"source:{source.id}", kind="source", name=source.name,
                        authority=source.authority, owner=source.owner)

    def add_document(self, doc: Document, cluster_id: str) -> None:
        node = f"doc:{doc.id}"
        self.g.add_node(node, kind="document", title=doc.title, cluster=cluster_id,
                        published=doc.published.isoformat() if doc.published else None)
        self.g.add_edge(f"source:{doc.source_id}", node, relation="published")
        for entity in doc.entities:
            self.g.add_node(f"entity:{entity.lower()}", kind="entity", name=entity)
            self.g.add_edge(node, f"entity:{entity.lower()}", relation="mentions")
        if cluster_id != doc.id:
            self.g.add_edge(node, f"doc:{cluster_id}", relation="duplicate_of")

    def add_verdict(self, verdict: Verdict, model: str) -> str:
        claim = "claim:" + hashlib.sha1(verdict.claim.encode()).hexdigest()[:12]
        history = []
        if claim in self.g:
            # re-verification replaces the evidence edges; earlier verdicts stay in `history`
            node = self.g.nodes[claim]
            history = node.get("history", []) + [(node["label"], node["confidence"], node.get("as_of"))]
            self.g.remove_edges_from([(u, v, k) for u, v, k in self.g.in_edges(claim, keys=True)])
        self.g.add_node(claim, kind="claim", text=verdict.claim, label=verdict.label.value,
                        confidence=verdict.confidence, model=model, history=history,
                        as_of=verdict.provenance.get("as_of"))
        for e in verdict.evidence:
            if e.label == Label.NOT_ENOUGH_INFO:
                continue
            relation = "supports" if e.label == Label.SUPPORTS else "refutes"
            self.g.add_edge(f"doc:{e.doc_id}", claim, relation=relation,
                            sentence=e.sentence, sentence_index=e.sentence_index,
                            confidence=round(e.confidence, 3))
        for a, b in verdict.conflicts:
            self.g.add_edge(f"doc:{a}", f"doc:{b}", relation="contradicts", claim=claim)
        return claim

    def provenance(self, claim_node: str) -> list[dict]:
        """Every path source -> document -> claim, with the relation and sentence."""
        paths = []
        for doc, _, data in self.g.in_edges(claim_node, data=True):
            for source, _, _ in self.g.in_edges(doc, data=True):
                if self.g.nodes[source].get("kind") == "source":
                    paths.append({"source": source, "document": doc,
                                  "relation": data["relation"], "sentence": data["sentence"]})
        return paths

    def stats(self) -> dict[str, int]:
        kinds: dict[str, int] = {}
        for _, data in self.g.nodes(data=True):
            kinds[data.get("kind", "?")] = kinds.get(data.get("kind", "?"), 0) + 1
        kinds["edges"] = self.g.number_of_edges()
        return kinds
