from datetime import datetime

import pytest

from vera.dense import DenseIndex, HashingEmbedder
from vera.lineage import Lineage
from vera.models import Document, Evidence, Label, Source
from vera.pipeline import Vera
from vera.retrieval import HybridRetriever
from vera.verify import aggregate, label_evidence

from conftest import KeywordNLI

CLAIM = "The city council approved the metro line budget"


def ev(doc, label, conf=0.9, cluster="", authority=0.5, source="s"):
    return Evidence(doc_id=doc, source_id=source, sentence="x", sentence_index=0,
                    label=label, confidence=conf, cluster_id=cluster, authority=authority)


def test_aggregate_supports():
    label, conf, sup, ref, n_sup, n_ref = aggregate([ev("a", Label.SUPPORTS), ev("b", Label.SUPPORTS)])
    assert label == Label.SUPPORTS and conf == 1.0 and (n_sup, n_ref) == (2, 0)


def test_aggregate_counts_duplicates_once():
    items = [ev("a", Label.SUPPORTS, cluster="c1"), ev("b", Label.SUPPORTS, cluster="c1"),
             ev("c", Label.REFUTES, cluster="c2")]
    label, conf, sup, ref, n_sup, n_ref = aggregate(items)
    assert (n_sup, n_ref) == (1, 1)
    assert sup == pytest.approx(ref)
    assert label == Label.NOT_ENOUGH_INFO  # balanced conflict is surfaced, not hidden


def test_aggregate_authority_breaks_tie():
    items = [ev("a", Label.SUPPORTS, authority=0.9), ev("b", Label.REFUTES, authority=0.1)]
    assert aggregate(items)[0] == Label.SUPPORTS


def test_aggregate_ignores_low_confidence_and_neutral():
    items = [ev("a", Label.SUPPORTS, conf=0.3), ev("b", Label.NOT_ENOUGH_INFO)]
    assert aggregate(items) == (Label.NOT_ENOUGH_INFO, 0.0, 0.0, 0.0, 0, 0)


def test_aggregate_refutes():
    assert aggregate([ev("a", Label.REFUTES), ev("b", Label.REFUTES, cluster="z")])[0] == Label.REFUTES


def test_label_evidence_sets_label_and_confidence():
    items = [Evidence("d", "s", "The council approved the metro line budget.", 0),
             Evidence("d", "s", "It will rain.", 1)]
    label_evidence(KeywordNLI(), CLAIM, items)
    assert [e.label for e in items] == [Label.SUPPORTS, Label.NOT_ENOUGH_INFO]
    assert items[0].confidence == 0.9


def test_lineage_owner_and_duplicate_groups():
    lineage = Lineage({"a": Source("a", "A", owner="o"), "b": Source("b", "B", owner="o"),
                       "c": Source("c", "C"), "d": Source("d", "D")})
    doc = lambda i, s: Document(i, s, "", "")  # noqa: E731
    lineage.register(doc("1", "a"))
    lineage.register(doc("2", "b"))
    lineage.register(doc("3", "c"))
    lineage.register(doc("4", "d"), duplicates=["3"])  # d republished c's copy
    assert lineage.group("1") == lineage.group("2")
    assert lineage.group("3") == lineage.group("4")
    assert lineage.group("1") != lineage.group("3")
    assert lineage.authority("zzz") == 0.5


def test_lineage_groups_do_not_depend_on_order():
    sources = {"w": Source("w", "W"), "x": Source("x", "X", owner="m"), "y": Source("y", "Y", owner="m")}
    lineage = Lineage(sources)
    lineage.register(Document("late", "y", "", ""))      # same owner as x
    lineage.register(Document("wire", "w", "", ""))
    lineage.register(Document("copy", "x", "", ""), duplicates=["wire"])
    assert lineage.group("late") == lineage.group("wire") == lineage.group("copy")


@pytest.fixture
def vera(sources, documents):
    system = Vera(HybridRetriever(dense=DenseIndex(HashingEmbedder())), KeywordNLI(), sources)
    dups = system.ingest(documents)
    assert dups == {"d2": ["d1"]}
    return system


def test_verify_end_to_end(vera):
    verdict = vera.verify(CLAIM)
    assert verdict.label == Label.SUPPORTS
    # wire copy (d1, d2) is one group; d2 and d5 share an owner -> all one group
    assert verdict.independent_supporting_sources == 1
    assert verdict.independent_refuting_sources == 1  # the blog
    assert verdict.conflicts and all(b == "d3" for _, b in verdict.conflicts)
    assert verdict.provenance["nli_model"] == "keyword-nli"
    data = verdict.to_dict()
    assert data["label"] == "SUPPORTS" and isinstance(data["evidence"][0]["label"], str)


def test_verify_as_of_only_uses_earlier_reporting(vera):
    early = vera.verify(CLAIM, as_of=datetime(2026, 3, 1, 23))
    assert early.label == Label.REFUTES  # only the blog existed then
    assert all(e.published <= datetime(2026, 3, 1, 23) for e in early.evidence)


def test_timeline(vera):
    steps = vera.timeline(CLAIM, [datetime(2026, 3, 6), datetime(2026, 3, 1, 23)])
    assert [label for _, label, _ in steps] == [Label.REFUTES, Label.SUPPORTS]


def test_graph_provenance(vera):
    verdict = vera.verify(CLAIM)
    node = verdict.provenance["graph_node"]
    paths = vera.graph.provenance(node)
    assert {p["relation"] for p in paths} == {"supports", "refutes"}
    assert any(p["source"] == "source:blog" for p in paths)
    stats = vera.graph.stats()
    assert stats["document"] == 5 and stats["source"] == 5 and stats["claim"] == 1


def test_unknown_source_is_registered(vera):
    vera.ingest([Document("d9", "newsite", "t", "Some unrelated text about sports results.")])
    assert "newsite" in vera.sources
    assert vera.graph.g.has_node("source:newsite")


def test_no_evidence_gives_not_enough_info(vera):
    verdict = vera.verify("Quantum zebras colonised Neptune")
    assert verdict.label == Label.NOT_ENOUGH_INFO


def test_reverify_replaces_edges_and_keeps_history(vera):
    first = vera.verify(CLAIM, as_of=datetime(2026, 3, 1, 23))
    second = vera.verify(CLAIM)
    node = second.provenance["graph_node"]
    assert node == first.provenance["graph_node"]
    paths = vera.graph.provenance(node)
    assert len(paths) == len({(p["document"], p["sentence"], p["source"]) for p in paths})
    assert vera.graph.g.nodes[node]["history"][0][0] == "REFUTES"
