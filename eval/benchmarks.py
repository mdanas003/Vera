"""Download and load the public benchmarks used to evaluate Vera.

* BEIR SciFact (Thakur et al., 2021): 5,183 abstracts, 300 test claims with
  relevance judgements -> evidence retrieval.
* SciFact (Wadden et al., 2020): claims with gold rationale sentences labelled
  SUPPORT / CONTRADICT -> claim verification.
"""

from __future__ import annotations

import csv
import io
import json
import tarfile
import zipfile
from pathlib import Path

import requests

DATA = Path(__file__).resolve().parent / "data"
BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
SCIFACT_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"


def _download(url: str) -> bytes:
    response = requests.get(url, timeout=300)
    response.raise_for_status()
    return response.content


def ensure_beir() -> Path:
    root = DATA / "scifact-beir"
    if not (root / "corpus.jsonl").exists():
        root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(_download(BEIR_URL))) as archive:
            for member in archive.namelist():
                name = member.split("scifact/", 1)[-1]
                if name and not member.endswith("/"):
                    target = root / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(archive.read(member))
    return root


def ensure_scifact() -> Path:
    root = DATA / "scifact"
    if not (root / "claims_dev.jsonl").exists():
        root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(_download(SCIFACT_URL)), mode="r:gz") as archive:
            for member in archive.getmembers():
                if member.isfile() and member.name.endswith(".jsonl"):
                    (root / Path(member.name).name).write_bytes(archive.extractfile(member).read())
    return root


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def load_beir():
    root = ensure_beir()
    corpus = {row["_id"]: row for row in read_jsonl(root / "corpus.jsonl")}
    queries = {row["_id"]: row["text"] for row in read_jsonl(root / "queries.jsonl")}
    qrels: dict[str, dict[str, int]] = {}
    with open(root / "qrels" / "test.tsv", encoding="utf-8") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            qrels.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
    return corpus, {q: queries[q] for q in qrels}, qrels


def load_scifact():
    root = ensure_scifact()
    corpus = {str(row["doc_id"]): row for row in read_jsonl(root / "corpus.jsonl")}
    claims = read_jsonl(root / "claims_dev.jsonl")
    return corpus, claims
