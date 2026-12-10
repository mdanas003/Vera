"""Vera: ingest documents, retrieve evidence, verify claims, explain the result."""

from __future__ import annotations

from datetime import datetime

from .dedup import DuplicateIndex
from .graph import EvidenceGraph
from .lineage import Lineage
from .models import Document, Evidence, Label, Source, Verdict
from .retrieval import Filters, HybridRetriever
from .text import split_sentences, tokenize
from .verify import NLIModel, aggregate, label_evidence


class Vera:
    def __init__(self, retriever: HybridRetriever, nli: NLIModel,
                 sources: list[Source] | None = None, dup_threshold: float = 0.2,
                 min_overlap: float = 0.3):
        self.retriever = retriever
        self.nli = nli
        # NLI models tend to call unrelated sentences contradictions, so a sentence
        # must contain this share of the claim's terms before it may vote.
        self.min_overlap = min_overlap
        self.sources = {s.id: s for s in (sources or [])}
        self.lineage = Lineage(self.sources)
        self.dups = DuplicateIndex(threshold=dup_threshold)
        self.graph = EvidenceGraph()
        for source in self.sources.values():
            self.graph.add_source(source)

    # ingestion -----------------------------------------------------------
    def ingest(self, docs: list[Document]) -> dict[str, list[str]]:
        """Index documents; return {doc_id: [ids it duplicates]} for new duplicates."""
        found = {}
        for doc in docs:
            if doc.source_id not in self.sources:
                self.sources[doc.source_id] = Source(doc.source_id, doc.source_id)
                self.graph.add_source(self.sources[doc.source_id])
            matches = self.dups.add(doc.id, doc.full_text)
            self.lineage.register(doc, matches)
            if matches:
                found[doc.id] = matches
        self.retriever.add(docs)
        for doc in docs:
            self.graph.add_document(doc, self.dups.cluster_of(doc.id))
        return found

    # evidence ------------------------------------------------------------
    def evidence_for(self, claim: str, k_docs: int = 5, k_sentences: int = 3,
                     filters: Filters | None = None) -> list[Evidence]:
        claim_terms = set(tokenize(claim))
        evidence = []
        for doc_id, score in self.retriever.search(claim, k=k_docs, filters=filters):
            doc = self.retriever.docs[doc_id]
            sentences = split_sentences(doc.text)
            # keep the sentences that share the most terms with the claim
            ranked = sorted(range(len(sentences)),
                            key=lambda i: -len(claim_terms & set(tokenize(sentences[i]))))
            for index in sorted(ranked[:k_sentences]):
                shared = claim_terms & set(tokenize(sentences[index]))
                if len(shared) < self.min_overlap * len(claim_terms):
                    continue
                evidence.append(Evidence(
                    doc_id=doc_id, source_id=doc.source_id, sentence=sentences[index],
                    sentence_index=index, retrieval_score=round(score, 4),
                    authority=self.lineage.authority(doc.source_id),
                    cluster_id=self.lineage.group(doc_id),
                    published=doc.published))
        return evidence

    # verification ----------------------------------------------------------
    def verify(self, claim: str, as_of: datetime | None = None, filters: Filters | None = None,
               k_docs: int = 5) -> Verdict:
        filters = filters or Filters()
        if as_of is not None:
            filters.published_before = as_of
        evidence = label_evidence(self.nli, claim, self.evidence_for(claim, k_docs, filters=filters))
        label, confidence, support, refute, n_sup, n_ref = aggregate(evidence)
        supporting = {e.doc_id for e in evidence if e.label == Label.SUPPORTS and e.confidence >= 0.5}
        refuting = {e.doc_id for e in evidence if e.label == Label.REFUTES and e.confidence >= 0.5}
        conflicts = sorted((a, b) for a in supporting for b in refuting)
        verdict = Verdict(
            claim=claim, label=label, confidence=confidence, support=support, refute=refute,
            independent_supporting_sources=n_sup, independent_refuting_sources=n_ref,
            evidence=evidence, conflicts=conflicts,
            provenance={
                "nli_model": self.nli.name,
                "retriever": {"bm25": True,
                              "dense": getattr(getattr(self.retriever.dense, "embedder", None), "name", None),
                              "reranker": getattr(self.retriever.reranker, "name", None)},
                "as_of": as_of.isoformat() if as_of else None,
                "documents_searched": len(self.retriever.docs),
            })
        verdict.provenance["graph_node"] = self.graph.add_verdict(verdict, self.nli.name)
        return verdict

    def timeline(self, claim: str, dates: list[datetime]) -> list[tuple[datetime, Label, float]]:
        """How the verdict changes as reporting accumulates (temporal reasoning)."""
        return [(d, (v := self.verify(claim, as_of=d)).label, v.confidence) for d in sorted(dates)]
