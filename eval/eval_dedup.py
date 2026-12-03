"""Syndication / near-duplicate detection on a synthetic benchmark.

Built from SciFact abstracts: N originals, each republished as 2 edited copies
(new headline, 1-2 sentences dropped, sentences reordered half the time, 5-25%
of words replaced, a boilerplate line added), plus 2 hard negatives per original:
the most similar other abstracts by BM25 (same topic, not copies). Settings are
tuned on a dev split and reported on a disjoint test split. Gold clusters are known, so
pairwise precision / recall / F1 of the MinHash-LSH clustering can be measured.

    python eval/eval_dedup.py [--n 500]
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from benchmarks import load_beir  # noqa: E402
from vera.bm25 import BM25  # noqa: E402
from vera.dedup import DuplicateIndex  # noqa: E402
from vera.text import split_sentences  # noqa: E402

BOILER = ["This story was originally published by a wire service.",
          "Reporting contributed by staff writers.", "Additional reporting by agencies."]


def republish(text: str, rng: random.Random) -> str:
    """An edited copy: drop 1-2 sentences, maybe reorder, replace 5-25% of words."""
    sentences = split_sentences(text)
    for _ in range(rng.choice([1, 2])):
        if len(sentences) > 3:
            sentences.pop(rng.randrange(len(sentences)))
    if rng.random() < 0.5:
        rng.shuffle(sentences)
    words = " ".join(sentences).split()
    rate = rng.uniform(0.05, 0.25)
    for i in rng.sample(range(len(words)), k=max(1, int(len(words) * rate))):
        words[i] = rng.choice(["reportedly", "officials", "new", "major", "local"])
    return f"Headline {rng.randrange(10**6)}. " + " ".join(words) + " " + rng.choice(BOILER)


def pairs_of(groups: dict[str, list[str]]) -> set[tuple[str, str]]:
    return {tuple(sorted(p)) for members in groups.values() for p in itertools.combinations(members, 2)}


def hard_negatives(originals, pool, per_original=2):
    """The abstracts most similar (BM25) to each original: same topic, not copies."""
    index = BM25()
    for i, text in enumerate(pool):
        index.add(str(i), text)
    chosen, used = [], set()
    for text in originals:
        hits = [int(d) for d, _ in index.search(" ".join(text.split()[:60]), k=10) if int(d) not in used]
        for i in hits[:per_original]:
            used.add(i)
            chosen.append(pool[i])
    return chosen


def build(originals, distractors, rng):
    docs, gold = [], defaultdict(list)
    for i, text in enumerate(originals):
        for j, body in enumerate([text, republish(text, rng), republish(text, rng)]):
            docs.append((f"o{i}-{j}", body))
            gold[f"o{i}"].append(f"o{i}-{j}")
    for i, text in enumerate(distractors):
        docs.append((f"x{i}", text))
    rng.shuffle(docs)
    return docs, gold


def score(docs, gold, threshold, k, bands):
    index = DuplicateIndex(threshold=threshold, k=k, bands=bands)
    t = time.perf_counter()
    for doc_id, text in docs:
        index.add(doc_id, text)
    elapsed = time.perf_counter() - t
    gold_pairs, pred_pairs = pairs_of(gold), pairs_of(index.clusters())
    tp = len(gold_pairs & pred_pairs)
    precision = tp / len(pred_pairs) if pred_pairs else 0.0
    recall = tp / len(gold_pairs)
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    return {"threshold": threshold, "shingle_k": k, "bands": bands, "documents": len(docs),
            "gold_duplicate_pairs": len(gold_pairs), "predicted_pairs": len(pred_pairs),
            "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
            "ms_per_document": round(1000 * elapsed / len(docs), 2)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=500)
    args = parser.parse_args()

    corpus, _, _ = load_beir()
    rng = random.Random(13)
    texts = [row["text"] for row in corpus.values() if len(row["text"].split()) > 80]
    rng.shuffle(texts)
    n = args.n
    # disjoint abstracts for the dev split (tuning) and the test split (reported)
    pool_dev, pool_test = texts[3 * n:3 * n + (len(texts) - 3 * n) // 2], texts[3 * n + (len(texts) - 3 * n) // 2:]
    dev_orig, test_orig = texts[:n // 2], texts[n:2 * n]
    dev = build(dev_orig, hard_negatives(dev_orig, pool_dev), random.Random(1))
    test = build(test_orig, hard_negatives(test_orig, pool_test), random.Random(2))

    grid = [(t, k, b) for k in (2, 3, 4, 5) for t in (0.2, 0.3, 0.4, 0.5) for b in (32, 64)]
    dev_rows = [score(*dev, t, k, b) for t, k, b in grid]
    best = max(dev_rows, key=lambda r: (r["f1"], r["precision"]))
    print("best on dev:", json.dumps(best))
    report = {"chosen_on_dev": {k: best[k] for k in ("threshold", "shingle_k", "bands")},
              "test": score(*test, best["threshold"], best["shingle_k"], best["bands"]),
              "test_default_settings": score(*test, 0.5, 5, 32),
              "dev_grid": dev_rows}
    print(json.dumps({k: v for k, v in report.items() if k != "dev_grid"}, indent=2))
    out = ROOT / "eval" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "dedup_synthetic.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
