import sys
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vera.models import Document, Label, Source  # noqa: E402


class KeywordNLI:
    """Deterministic stand-in for an NLI model.

    Premise contains 'not' or 'denied' and shares words with the claim -> REFUTES;
    shares at least 3 content words -> SUPPORTS; otherwise NEUTRAL.
    """

    name = "keyword-nli"

    def predict(self, pairs):
        from vera.text import tokenize
        out = []
        for premise, hypothesis in pairs:
            overlap = len(set(tokenize(premise)) & set(tokenize(hypothesis)))
            negated = any(w in premise.lower().split() for w in ("not", "denied", "false"))
            if overlap >= 2 and negated:
                probs = {Label.REFUTES: 0.9, Label.SUPPORTS: 0.05, Label.NOT_ENOUGH_INFO: 0.05}
            elif overlap >= 3:
                probs = {Label.SUPPORTS: 0.9, Label.REFUTES: 0.05, Label.NOT_ENOUGH_INFO: 0.05}
            else:
                probs = {Label.NOT_ENOUGH_INFO: 0.9, Label.SUPPORTS: 0.05, Label.REFUTES: 0.05}
            out.append(probs)
        return out


WIRE = ("The city council approved the new metro line budget of 4 billion on Monday. "
        "Construction of the metro line will start in March next year. "
        "The mayor said the line will connect the airport to the central station.")


@pytest.fixture
def sources():
    return [
        Source("wire", "Global Wire", authority=0.9),
        Source("daily", "City Daily", authority=0.7, owner="mediaco"),
        Source("evening", "Evening Post", authority=0.6, owner="mediaco"),
        Source("blog", "Random Blog", authority=0.2),
        Source("gazette", "Gazette", authority=0.8),
    ]


@pytest.fixture
def documents():
    return [
        Document("d1", "wire", "Council approves metro budget", WIRE,
                 published=datetime(2026, 3, 2), entities=("City Council", "Metro")),
        Document("d2", "daily", "Metro line gets the green light", WIRE.replace("Monday", "Monday evening"),
                 published=datetime(2026, 3, 3), entities=("City Council", "Metro")),
        Document("d3", "blog", "Metro budget rumours",
                 "The council has not approved the metro line budget. The vote was postponed again.",
                 published=datetime(2026, 3, 1), entities=("Metro",)),
        Document("d4", "gazette", "Weather this week",
                 "Heavy rain is expected across the region on Thursday. Temperatures will fall.",
                 published=datetime(2026, 3, 4)),
        Document("d5", "evening", "Council confirms metro funding",
                 "City council members approved the metro line budget after a long debate. "
                 "The approved budget covers the airport metro line.",
                 published=datetime(2026, 3, 5), entities=("City Council", "Metro")),
    ]
