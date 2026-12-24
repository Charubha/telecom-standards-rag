# Telecommunications Standards Retrieval System

A citation-grounded hybrid RAG service for **3GPP specifications** and **Samsung 6G research documents**, built with **Python 3.13, FastAPI, Qdrant, BM25, Cross-Encoder reranking, and Docker**.

> **Corpus note:** `data/corpus/` contains concise educational technical summaries modeled after 3GPP `TS 38.300` (Rel-17 v17.4.0 & Rel-18 v18.0.0), `TS 38.331` (v17.5.0), `TS 23.501` (v17.8.0), and Samsung Research 6G Vision/Spectrum white papers. You can drop official public `.md`, `.txt`, or `.pdf` specifications into `data/corpus/` and re-run `/ingest`.

## Features
- **Section-aware ingestion** (`app/ingestion.py`): Parses YAML frontmatter (`doc_id`, `version`, `release`), tracks heading breadcrumbs (`2. NG-RAN Architecture > 2.2 gNB Functional Split`), supports `.md`, `.txt`, and `.pdf`, and prefixes every chunk with release context.
- **Incremental indexing**: Deterministic UUID chunk IDs + SHA-256 `IndexManifest` classify every `(doc_id, version)` as `added`, `updated`, or `unchanged` (skipping untouched files).
- **Hybrid retrieval + reranking** (`app/retrieval.py`): Qdrant dense cosine search (`all-MiniLM-L6-v2`) + `BM25Okapi` sparse keyword search (preserving telecom codes like `38.300`, `RRC_INACTIVE`, `FR2-2`) merged with **Reciprocal Rank Fusion (RRF)** and reranked by `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Metadata version filtering**: Filter queries by `doc_id`, `version`, or `release` so Rel-17 and Rel-18 specs never collide.
- **Citation-grounded QA & abstention** (`app/generator.py`): Returns inline `[doc_id vX.Y | section]` citations and abstains when the top reranker score falls below `MIN_RERANK_SCORE`. Supports pluggable **Gemini API** (free tier) or zero-cost **extractive** fallback.
- **FastAPI service** (`app/main.py`): `/health`, `/documents`, `/ingest`, `/query`, and interactive OpenAPI docs at `/docs`.

## Architecture
```text
Markdown/TXT/PDF Specs (with version metadata)
        │
        ▼
Section-Aware Chunker + SHA-256 Manifest  ──(incremental skip/update)──┐
        │                                                              │
        ▼                                                              ▼
  Qdrant (Dense Vectors)  +  BM25Okapi (Sparse Keywords)        index_manifest.json
        │                         │
        └───────── RRF Fusion ────┘
                       │
                       ▼
        Cross-Encoder Reranker (top-K)
                       │
         ┌─────────────┴─────────────┐
         ▼                           ▼
  Below threshold?              Above threshold
  → Abstain cleanly      → Grounded answer + [doc_id vX.Y | section]
```

## Measured Evaluation Results (`data/eval_set.jsonl` — 12 answerable + 3 unanswerable)

| Metric | Offline (`offline-hash-384` + lexical) | Neural (`all-MiniLM-L6-v2` + `ms-marco-MiniLM-L-6-v2`) |
|---|---:|---:|
| **Recall@4** | `1.0000` | **`1.0000`** |
| **MRR** | `0.9167` | **`0.9444`** |
| **Citation Correctness** | `1.0000` | **`1.0000`** |
| **Answer Keyword Coverage** | `0.9167` | **`1.0000`** |
| **Abstention Accuracy** | `1.0000` | **`1.0000`** |
| **False Abstention Rate** | `0.0000` | **`0.0000`** |
| **Latency P50 / P95 (CPU)** | `0.81 ms / 1.31 ms` | **`216.82 ms / 256.49 ms`** |

*Note: Latency numbers reflect local CPU execution on a small 31-chunk corpus. Re-run `scripts/evaluate.py` whenever you add documents or change thresholds.*

## Quickstart (Windows PowerShell)
```powershell
# 1. Create and activate Python 3.13 virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Optional: copy .env.example to .env and add GEMINI_API_KEY
copy .env.example .env

# 4. Run tests
pytest -v

# 5. Ingest corpus (run twice to see incremental skip!)
python scripts/ingest_sample.py
python scripts/ingest_sample.py

# 6. Run evaluation benchmark
python scripts/evaluate.py --output eval_results/neural.json
# (or zero-download offline mode:)
python scripts/evaluate.py --offline --output eval_results/offline.json

# 7. Start FastAPI server (Swagger UI at http://127.0.0.1:8000/docs)
uvicorn app.main:app --reload
```

## Example `/query` Request
```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is L1/L2 Triggered Mobility in Release 18?", "version": "18.0.0"}'
```

## Docker Deployment
```bash
docker compose up --build
```
The service listens on `http://localhost:8000` with persistent storage mounted at `rag_storage`. To spin up a standalone Qdrant container alongside it:
```bash
docker compose --profile qdrant-server up --build
```

## Study Notes
See [STUDY_NOTES.md](STUDY_NOTES.md) for plain-English explanations and interview talking points mapped directly to each module.
