import pytest

pytest.importorskip("httpx")
from conftest import KeywordNLI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from web.app import app, get_nli  # noqa: E402

WIRE = "The city council approved the new metro line budget on Monday. Work starts in March."


@pytest.fixture
def client():
    app.dependency_overrides[get_nli] = KeywordNLI
    yield TestClient(app)
    app.dependency_overrides.clear()


def ask(client, **extra):
    reports = [
        {"source": "Wire", "authority": 0.9, "published": "2026-03-02", "text": WIRE},
        {"source": "Daily", "published": "2026-03-03", "text": WIRE},
        {"source": "Blog", "authority": 0.2, "published": "2026-03-01",
         "text": "The council has not approved the metro line budget."},
    ]
    return client.post("/api/verify", json={
        "claim": "The city council approved the metro line budget", "reports": reports, **extra})


def test_copies_count_once(client):
    result = ask(client).json()
    assert result["label"] == "SUPPORTS"
    assert result["independent_supporting_sources"] == 1
    assert result["duplicates"]


def test_as_of_ignores_later_reports(client):
    assert ask(client, as_of="2026-03-01").json()["label"] == "REFUTES"


def test_bad_input_is_rejected(client):
    assert client.post("/api/verify", json={"claim": "x", "reports": []}).status_code == 422


def test_page_loads(client):
    assert "Vera" in client.get("/").text


def test_unrelated_sentences_cannot_vote(client):
    # NLI models often label unrelated text a contradiction; it must not count.
    class Contradicts:
        name = "always-refutes"

        def predict(self, pairs):
            from vera.models import Label
            return [{Label.REFUTES: 1.0, Label.SUPPORTS: 0.0, Label.NOT_ENOUGH_INFO: 0.0}
                    for _ in pairs]

    app.dependency_overrides[get_nli] = Contradicts
    result = client.post("/api/verify", json={
        "claim": "The city council approved the metro line budget",
        "reports": [{"source": "A", "text": "The metro opens on Thursday. Heavy rain is expected."}],
    }).json()
    assert result["label"] == "NOT_ENOUGH_INFO" and not result["evidence"]
