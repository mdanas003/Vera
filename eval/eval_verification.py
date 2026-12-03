"""Claim verification on the SciFact dev set (300 claims).

1. Oracle evidence: NLI on (gold rationale sentences, claim) for SUPPORT /
   CONTRADICT pairs, and on the two most claim-like sentences of a cited
   abstract without a rationale for NOT_ENOUGH_INFO. 3-class accuracy, macro-F1.
2. End to end: the full Vera pipeline (hybrid retrieval over all 5,183
   abstracts, sentence selection, NLI, aggregation) predicts a claim-level label.

    python eval/eval_verification.py [--model cross-encoder/nli-deberta-v3-base]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from benchmarks import load_scifact  # noqa: E402
from vera.models import Document, Label  # noqa: E402
from vera.pipeline import Vera  # noqa: E402
from vera.retrieval import HybridRetriever  # noqa: E402
from vera.text import tokenize  # noqa: E402
from vera.verify import CrossEncoderNLI  # noqa: E402

GOLD = {"SUPPORT": Label.SUPPORTS, "CONTRADICT": Label.REFUTES}
RESULTS = ROOT / "eval" / "results"


def macro_f1(gold: list[Label], pred: list[Label]) -> tuple[float, dict]:
    per = {}
    for label in Label:
        tp = sum(g == p == label for g, p in zip(gold, pred))
        fp = sum(p == label != g for g, p in zip(gold, pred))
        fn = sum(g == label != p for g, p in zip(gold, pred))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        per[label.value] = round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0
    return round(sum(per.values()) / len(per), 4), per


def oracle_pairs(corpus: dict, claims: list[dict]) -> tuple[list[tuple[str, str]], list[Label]]:
    pairs, gold = [], []
    for claim in claims:
        evidence = claim.get("evidence", {})
        for doc_id in claim.get("cited_doc_ids", []):
            doc = corpus.get(str(doc_id))
            if doc is None:
                continue
            sentences = doc["abstract"]
            if str(doc_id) in evidence:
                for item in evidence[str(doc_id)]:
                    premise = " ".join(sentences[i] for i in item["sentences"])
                    pairs.append((premise, claim["claim"]))
                    gold.append(GOLD[item["label"]])
            else:
                terms = set(tokenize(claim["claim"]))
                best = sorted(range(len(sentences)),
                              key=lambda i: -len(terms & set(tokenize(sentences[i]))))[:2]
                pairs.append((" ".join(sentences[i] for i in sorted(best)), claim["claim"]))
                gold.append(Label.NOT_ENOUGH_INFO)
    return pairs, gold


def claim_label(claim: dict) -> Label:
    labels = {item["label"] for items in claim.get("evidence", {}).values() for item in items}
    if "SUPPORT" in labels and "CONTRADICT" not in labels:
        return Label.SUPPORTS
    if "CONTRADICT" in labels and "SUPPORT" not in labels:
        return Label.REFUTES
    return Label.NOT_ENOUGH_INFO if not labels else Label.SUPPORTS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="cross-encoder/nli-deberta-v3-small")
    parser.add_argument("--k-docs", type=int, default=3)
    args = parser.parse_args()

    corpus, claims = load_scifact()
    nli = CrossEncoderNLI(args.model)
    report = {"model": args.model, "claims": len(claims)}

    pairs, gold = oracle_pairs(corpus, claims)
    t = time.perf_counter()
    pred = [max(p, key=p.get) for p in nli.predict(pairs)]
    f1, per = macro_f1(gold, pred)
    report["oracle"] = {
        "pairs": len(pairs), "label_counts": {k.value: v for k, v in Counter(gold).items()},
        "accuracy": round(sum(g == p for g, p in zip(gold, pred)) / len(gold), 4),
        "macro_f1": f1, "f1_per_label": per,
        "ms_per_pair": round(1000 * (time.perf_counter() - t) / len(pairs), 1),
    }
    print(json.dumps(report["oracle"]), flush=True)

    docs = [Document(id=i, source_id="scifact", title=row["title"], text=" ".join(row["abstract"]))
            for i, row in corpus.items()]
    vera = Vera(HybridRetriever(), nli)
    vera.retriever.add(docs, embed=False)  # BM25 here; dense/hybrid numbers are in eval_retrieval
    t = time.perf_counter()
    gold_c, pred_c = [], []
    for claim in claims:
        gold_c.append(claim_label(claim))
        pred_c.append(vera.verify(claim["claim"], k_docs=args.k_docs).label)
    f1, per = macro_f1(gold_c, pred_c)
    report["end_to_end"] = {
        "claims": len(claims), "label_counts": {k.value: v for k, v in Counter(gold_c).items()},
        "accuracy": round(sum(g == p for g, p in zip(gold_c, pred_c)) / len(gold_c), 4),
        "macro_f1": f1, "f1_per_label": per,
        "s_per_claim": round((time.perf_counter() - t) / len(claims), 2),
    }
    print(json.dumps(report["end_to_end"]), flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    name = args.model.split("/")[-1]
    (RESULTS / f"verification_scifact_{name}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
