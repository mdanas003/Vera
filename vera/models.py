"""Data contracts: Source -> Document -> Claim -> Evidence -> Verdict.

Raw documents are kept unchanged; every derived object records where it came
from (document id, sentence index, model name) so results can be audited.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum


class Label(str, Enum):
    SUPPORTS = "SUPPORTS"
    REFUTES = "REFUTES"
    NOT_ENOUGH_INFO = "NOT_ENOUGH_INFO"


@dataclass(frozen=True)
class Source:
    """A publisher. `authority` is a prior in [0, 1] (editorial standards, track record)."""

    id: str
    name: str
    authority: float = 0.5
    owner: str = ""  # outlets with the same owner are not independent


@dataclass
class Document:
    id: str
    source_id: str
    title: str
    text: str
    published: datetime | None = None
    url: str = ""
    entities: tuple[str, ...] = ()
    language: str = "en"

    @property
    def full_text(self) -> str:
        return f"{self.title}\n{self.text}" if self.title else self.text


@dataclass
class Evidence:
    """One passage that bears on a claim, with the signals used to weigh it."""

    doc_id: str
    source_id: str
    sentence: str
    sentence_index: int
    retrieval_score: float = 0.0
    label: Label = Label.NOT_ENOUGH_INFO
    confidence: float = 0.0
    authority: float = 0.5
    cluster_id: str = ""  # near-duplicate / syndication cluster
    published: datetime | None = None


@dataclass
class Verdict:
    claim: str
    label: Label
    confidence: float
    support: float
    refute: float
    independent_supporting_sources: int
    independent_refuting_sources: int
    evidence: list[Evidence] = field(default_factory=list)
    conflicts: list[tuple[str, str]] = field(default_factory=list)
    provenance: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["label"] = self.label.value
        for item in data["evidence"]:
            item["label"] = item["label"].value if isinstance(item["label"], Label) else item["label"]
            if item["published"]:
                item["published"] = item["published"].isoformat()
        return data
