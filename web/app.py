"""Web API and page for Vera.

    uvicorn web.app:app --reload      # http://127.0.0.1:8000
"""

from __future__ import annotations

import threading
from datetime import date, datetime, time
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from vera.models import Document, Source
from vera.pipeline import Vera
from vera.retrieval import HybridRetriever
from vera.verify import NLIModel

PAGE = Path(__file__).with_name("index.html")
app = FastAPI(title="Vera", description="Evidence-centric claim verification")

_nli: NLIModel | None = None
_lock = threading.Lock()


def get_nli() -> NLIModel:
    """Load the model once, on the first request that needs it."""
    global _nli
    with _lock:
        if _nli is None:
            from vera.onnx_nli import OnnxNLI
            _nli = OnnxNLI()
    return _nli


class Report(BaseModel):
    source: str = Field(min_length=1, max_length=80)
    owner: str = Field("", max_length=80)
    authority: float = Field(0.5, ge=0, le=1)
    published: date | None = None
    title: str = Field("", max_length=200)
    text: str = Field(min_length=1, max_length=4000)


class VerifyRequest(BaseModel):
    claim: str = Field(min_length=3, max_length=300)
    as_of: date | None = None
    reports: list[Report] = Field(min_length=1, max_length=10)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(PAGE)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": _nli is not None}


@app.post("/api/verify")
def verify(request: VerifyRequest, nli: NLIModel = Depends(get_nli)) -> dict:
    sources: dict[str, Source] = {}
    docs = []
    for number, report in enumerate(request.reports, start=1):
        key = report.source.strip().lower()
        sources.setdefault(key, Source(key, report.source.strip(), report.authority,
                                       report.owner.strip().lower()))
        docs.append(Document(
            f"r{number}", key, report.title, report.text,
            datetime.combine(report.published, time()) if report.published else None))
    vera = Vera(HybridRetriever(), nli, list(sources.values()))
    duplicates = vera.ingest(docs)
    as_of = datetime.combine(request.as_of, time.max) if request.as_of else None
    verdict = vera.verify(request.claim, as_of=as_of, k_docs=len(docs)).to_dict()
    for item in verdict["evidence"]:
        item["source_name"] = sources[item["source_id"]].name
    verdict["duplicates"] = duplicates
    return verdict
