"""Claim verification with natural language inference (NLI).

Each evidence sentence gets an entailment / contradiction / neutral judgement.
Sentences are then combined into one verdict, weighted by source authority and
counting near-duplicate copies (one syndication cluster) only once.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Protocol

import numpy as np

from .models import Evidence, Label


class NLIModel(Protocol):
    name: str

    def predict(self, pairs: list[tuple[str, str]]) -> list[dict[Label, float]]:
        """(premise, hypothesis) -> probabilities for the three labels."""


class CrossEncoderNLI:
    """sentence-transformers NLI cross-encoder (labels: contradiction, entailment, neutral)."""

    LABELS = (Label.REFUTES, Label.SUPPORTS, Label.NOT_ENOUGH_INFO)

    def __init__(self, model: str = "cross-encoder/nli-deberta-v3-small", device: str | None = None):
        from sentence_transformers import CrossEncoder
        self.name = model
        self.model = CrossEncoder(model, device=device)

    def predict(self, pairs: list[tuple[str, str]]) -> list[dict[Label, float]]:
        if not pairs:
            return []
        logits = np.asarray(self.model.predict(pairs, batch_size=32))
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        return [dict(zip(self.LABELS, map(float, row))) for row in probs]


def label_evidence(model: NLIModel, claim: str, evidence: list[Evidence]) -> list[Evidence]:
    predictions = model.predict([(e.sentence, claim) for e in evidence])
    for item, probs in zip(evidence, predictions):
        item.label = max(probs, key=probs.get)
        item.confidence = probs[item.label]
    return evidence


def aggregate(evidence: list[Evidence], threshold: float = 0.5,
              margin: float = 0.15) -> tuple[Label, float, float, float, int, int]:
    """Combine labelled evidence into (label, confidence, support, refute, n_sup, n_ref).

    Within one syndication cluster only the strongest sentence per direction
    counts. Each cluster's vote is weighted by its best source authority.
    """
    best: dict[tuple[str, Label], float] = defaultdict(float)
    supporting_clusters: set[str] = set()
    refuting_clusters: set[str] = set()
    for e in evidence:
        if e.label == Label.NOT_ENOUGH_INFO or e.confidence < threshold:
            continue
        cluster = e.cluster_id or e.doc_id
        weight = e.confidence * (0.5 + e.authority)
        key = (cluster, e.label)
        best[key] = max(best[key], weight)
        (supporting_clusters if e.label == Label.SUPPORTS else refuting_clusters).add(cluster)
    support = sum(w for (_, label), w in best.items() if label == Label.SUPPORTS)
    refute = sum(w for (_, label), w in best.items() if label == Label.REFUTES)
    total = support + refute
    if total == 0:
        return Label.NOT_ENOUGH_INFO, 0.0, 0.0, 0.0, 0, 0
    share = support / total
    if share >= 0.5 + margin:
        label, confidence = Label.SUPPORTS, share
    elif share <= 0.5 - margin:
        label, confidence = Label.REFUTES, 1 - share
    else:  # evidence on both sides: surface the conflict instead of picking one
        label, confidence = Label.NOT_ENOUGH_INFO, 1 - abs(share - 0.5) * 2
    return (label, round(confidence, 3), round(support, 3), round(refute, 3),
            len(supporting_clusters), len(refuting_clusters))
