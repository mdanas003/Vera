"""Small end-to-end example with five made-up news reports.

    python examples/demo.py            # real NLI model (downloads on first run)
    python examples/demo.py --offline  # keyword stand-in, no downloads
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vera.models import Document, Source  # noqa: E402
from vera.pipeline import Vera  # noqa: E402
from vera.retrieval import HybridRetriever  # noqa: E402

WIRE = ("The city council approved the new metro line budget on Monday. "
        "Construction of the metro line will start in March next year.")

SOURCES = [
    Source("wire", "Global Wire", authority=0.9),
    Source("daily", "City Daily", authority=0.7, owner="mediaco"),
    Source("evening", "Evening Post", authority=0.6, owner="mediaco"),
    Source("blog", "Random Blog", authority=0.2),
    Source("gazette", "Gazette", authority=0.8),
]

DOCS = [
    Document("d1", "wire", "Council approves metro budget", WIRE, datetime(2026, 3, 2)),
    Document("d2", "daily", "Metro line gets the green light", WIRE, datetime(2026, 3, 3)),
    Document("d3", "blog", "Metro budget rumours",
             "The council has not approved the metro line budget. The vote was postponed.",
             datetime(2026, 3, 1)),
    Document("d4", "gazette", "Council votes on metro",
             "Council members voted to approve the budget for the metro line on Monday.",
             datetime(2026, 3, 2)),
    Document("d5", "evening", "Weather", "Heavy rain is expected on Thursday.", datetime(2026, 3, 4)),
]


def main() -> None:
    if "--offline" in sys.argv:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
        from conftest import KeywordNLI
        nli = KeywordNLI()
    else:
        from vera.verify import CrossEncoderNLI
        nli = CrossEncoderNLI()
    vera = Vera(HybridRetriever(), nli, SOURCES)
    print("duplicates:", vera.ingest(DOCS))
    claim = "The city council approved the metro line budget"
    for as_of in (datetime(2026, 3, 1, 23), None):
        verdict = vera.verify(claim, as_of=as_of)
        print(f"\nas of {as_of or 'now'}: {verdict.label.value} ({verdict.confidence}), "
              f"independent support {verdict.independent_supporting_sources}, "
              f"independent refute {verdict.independent_refuting_sources}")
    print(json.dumps(vera.graph.provenance(verdict.provenance["graph_node"]), indent=2))
    print("graph:", vera.graph.stats())


if __name__ == "__main__":
    main()
