"""Choose and test the relevance gate (Vera.min_overlap) on SciFact.

NLI models often call an unrelated sentence a contradiction. The gate lets a
sentence vote only if it contains at least this share of the claim's terms.
The threshold is chosen on training claims and reported once on the dev claims.

    python eval/eval_relevance_gate.py
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

from benchmarks import load_scifact  # noqa: E402
from eval_verification import claim_label, macro_f1  # noqa: E402
from vera.models import Document  # noqa: E402
from vera.pipeline import Vera  # noqa: E402
from vera.retrieval import HybridRetriever  # noqa: E402
from vera.text import tokenize  # noqa: E402
from vera.verify import CrossEncoderNLI, aggregate, label_evidence  # noqa: E402

GATES = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6]


def overlap(claim: str, sentence: str) -> float:
    terms = set(tokenize(claim))
    return len(terms & set(tokenize(sentence))) / max(1, len(terms))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="cross-encoder/nli-deberta-v3-base")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    corpus, dev = load_scifact()
    path = next((ROOT / "eval" / "data").rglob("claims_train.jsonl"))
    train = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    train = random.Random(0).sample(train, 300)

    nli = CrossEncoderNLI(args.model, device=args.device)
    vera = Vera(HybridRetriever(), nli, min_overlap=0.0)
    vera.retriever.add([Document(i, "scifact", row["title"], " ".join(row["abstract"]))
                        for i, row in corpus.items()], embed=False)

    def scores(claims: list[dict]) -> dict[float, dict]:
        gold = [claim_label(c) for c in claims]
        labelled = [label_evidence(nli, c["claim"], vera.evidence_for(c["claim"], k_docs=3))
                    for c in claims]
        out = {}
        for gate in GATES:
            pred = [aggregate([replace(e) for e in ev if overlap(c["claim"], e.sentence) >= gate])[0]
                    for c, ev in zip(claims, labelled)]
            f1, per = macro_f1(gold, pred)
            out[gate] = {"accuracy": round(sum(g == p for g, p in zip(gold, pred)) / len(gold), 4),
                         "macro_f1": f1, "f1_per_label": per}
        return out

    on_train = scores(train)
    best = max(GATES, key=lambda g: on_train[g]["macro_f1"])
    on_dev = scores(dev)
    report = {"model": args.model, "chosen_on_train": best, "train": on_train,
              "dev_without_gate": on_dev[0.0], "dev_with_gate": on_dev[best]}
    print(json.dumps(report, indent=2))
    (ROOT / "eval" / "results" / "relevance_gate.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
