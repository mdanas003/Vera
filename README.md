# Vera

**Live demo:** https://vera-delta-brown.vercel.app

Vera is an evidence-centric news intelligence engine. Given a claim, it finds
the passages that bear on it, decides whether they support or contradict it,
counts how many *independent* sources stand on each side, and keeps an
auditable trail from every conclusion back to the exact sentence and source.

```
Source → Document → (dedup / lineage) → hybrid retrieval → evidence sentences
       → NLI verification → independence-weighted verdict → knowledge graph
```

## What is implemented

| Stage | Module | How |
|---|---|---|
| Data contracts | `vera/models.py` | `Source`, `Document`, `Evidence`, `Verdict`; raw text kept apart from derived results |
| Near-duplicate / syndication detection | `vera/dedup.py` | MinHash (128 permutations, vectorised) + LSH banding, exact Jaccard check, union-find clusters |
| Source lineage and independence | `vera/lineage.py` | Same owner or same wire copy ⇒ not independent (transitive, union-find) |
| Lexical retrieval | `vera/bm25.py` | Okapi BM25 over an inverted index |
| Dense retrieval | `vera/dense.py` | `nomic-embed-text` via a local Ollama, cosine index |
| Hybrid retrieval | `vera/retrieval.py` | Reciprocal Rank Fusion, metadata / date ("as of") / entity filters, cross-encoder re-ranking |
| Claim verification | `vera/verify.py` | NLI cross-encoder per evidence sentence; verdict weighted by source authority, one vote per independent group; balanced evidence is reported as a conflict, not hidden |
| Temporal reasoning | `vera/pipeline.py` | `verify(claim, as_of=…)` uses only reporting published before a date; `timeline()` shows how the verdict changes |
| Knowledge graph and provenance | `vera/graph.py` | networkx graph Source → Document → Claim with `supports` / `refutes` / `contradicts` / `duplicate_of` edges; `provenance()` returns every path to a claim |

## Quick start

```bash
python -m venv .venv && .venv/Scripts/activate        # Windows; source .venv/bin/activate on Linux
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
ollama pull nomic-embed-text                            # only for dense retrieval
python -m pytest -q                                     # unit tests, no models needed
python examples/demo.py                                 # small end-to-end example
uvicorn web.app:app                                     # web demo on http://127.0.0.1:8000
```

```python
from vera.pipeline import Vera
from vera.retrieval import HybridRetriever, CrossEncoderReranker
from vera.dense import DenseIndex, OllamaEmbedder
from vera.verify import CrossEncoderNLI

vera = Vera(HybridRetriever(dense=DenseIndex(OllamaEmbedder()),
                            reranker=CrossEncoderReranker()),
            CrossEncoderNLI(), sources=[...])
vera.ingest(documents)
verdict = vera.verify("The council approved the metro budget", as_of=some_date)
verdict.label, verdict.independent_supporting_sources, verdict.conflicts
vera.graph.provenance(verdict.provenance["graph_node"])
```

## Evaluation

All numbers are reproducible with the scripts in `eval/` (datasets download on first run).

### Evidence retrieval — BEIR SciFact (5,183 abstracts, 300 test claims)

`python eval/eval_retrieval.py`

| Configuration | nDCG@10 | Recall@10 | Recall@100 | MRR@10 |
|---|---|---|---|---|
| BM25 (this implementation) | 0.646 | 0.767 | 0.866 | 0.611 |
| Dense, nomic-embed-text | **0.703** | **0.844** | 0.928 | 0.667 |
| Hybrid BM25 + dense (RRF) | 0.699 | 0.809 | **0.955** | **0.670** |
| Hybrid + ms-marco-MiniLM-L-6 re-ranking (top 50) | 0.693 | 0.822 | **0.955** | 0.661 |

The BM25 score is close to the published BEIR BM25 baseline for SciFact (0.665),
which checks the implementation. Hybrid fusion does not beat dense on nDCG@10
here, but it finds the most relevant abstracts in the top 100, which is the
candidate set the re-ranker and the verifier work from. The MS MARCO
re-ranker (trained on web search queries) does not help on scientific claims;
a domain-specific re-ranker is a next step.

### Claim verification — SciFact dev (300 claims), zero-shot NLI

`python eval/eval_verification.py --model <model>`

| Model | Gold evidence: accuracy | Gold evidence: macro-F1 | Full pipeline (BM25, 3 docs): accuracy |
|---|---|---|---|
| cross-encoder/nli-deberta-v3-small | 0.488 | 0.491 | 0.400 |
| cross-encoder/nli-deberta-v3-base | **0.569** | **0.581** | 0.407 |

Chance is 0.33 (three classes). Both models were trained on general-domain NLI
and never saw scientific claims; fine-tuning on SciFact's training split is the
obvious next step.

#### Relevance gate

`python eval/eval_relevance_gate.py`

NLI models often call a sentence that has nothing to do with the claim a
contradiction. A sentence may therefore vote only if it contains at least 30% of
the claim's terms. The cutoff was chosen on 300 training claims and then tested
once on the 300 dev claims (full pipeline, nli-deberta-v3-base):

| | Accuracy | Macro-F1 |
|---|---|---|
| Without the gate | 0.407 | 0.398 |
| With the gate | **0.490** | **0.466** |

### Syndication / near-duplicate detection — synthetic benchmark

`python eval/eval_dedup.py`

1,000 SciFact abstracts republished as 2 edited copies each (new headline, 1–2
sentences dropped, sentences reordered half the time, 5–25% of words replaced),
plus 2 on-topic hard negatives per original (nearest abstracts by BM25).
Settings (word bigrams, threshold 0.2, 64 LSH bands) were chosen on a dev split;
the test split (2,489 documents, 1,500 duplicate pairs) gives **precision 1.00,
recall 1.00** at 0.5 ms per document. The earlier defaults (5-word shingles,
threshold 0.5) found only 1.3% of the pairs. This benchmark is synthetic; real
syndicated news with heavier rewriting will be harder.

### Tests

`python -m pytest -q`: 43 tests (text, MinHash/LSH, BM25, dense index, RRF,
filters, re-ranking, verdict aggregation, lineage, as-of verification, timeline,
provenance graph), no model downloads needed.

## Design principles

- Evidence before synthesis: no verdict without the sentences behind it.
- Raw documents are never changed; derived results record the model and settings used.
- External text is untrusted input.
- Uncertainty is visible: conflicting evidence gives a conflict, not a forced answer.
- Copies are not corroboration: syndicated and same-owner reports count once.
- Components are evaluated on stated datasets with baselines before they are trusted.

## Next steps

Claim extraction from raw articles, event clustering, multilingual retrieval,
and a news-domain benchmark (the current verification numbers are on
scientific claims).
