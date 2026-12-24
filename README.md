# Telecommunications Standards Retrieval System

A citation-grounded hybrid RAG service currently searching the **Samsung 6G white paper PDF** (*The Next Hyper-Connected Experience for All*), built with **Python 3.13, FastAPI, Qdrant, BM25, Cross-Encoder reranking, and Docker**.

> **Corpus note:** The active search corpus in `data/corpus/` contains **only** the Samsung 6G white paper PDF (`The_Next_Hyper-connected_Experience_for_All.pdf`). Because `data/corpus/*.pdf` is excluded from Git, **a fresh download/clone has no PDF** — you must download the Samsung 6G white paper PDF yourself and place it in `data/corpus/` before running ingestion. The older AI-written summary Markdown files have been moved to `data/summaries/` for automated tests and the legacy `scripts/evaluate.py` harness; they are not part of the active search corpus.

## Features
- **Ingestion & chunking** (`app/ingestion.py`): Extracts PDF text page-by-page using `pypdf` (`# Page N` headings) with overlapping chunks prefixed by document and section context. Also supports `.md` and `.txt` files with optional YAML frontmatter (`doc_id`, `version`, `release`) and heading breadcrumbs.
- **Incremental indexing**: Deterministic UUID chunk IDs + SHA-256 `IndexManifest` classify every `(doc_id, version)` as `added`, `updated`, or `unchanged` (skipping untouched files).
- **Hybrid retrieval + reranking** (`app/retrieval.py`): Qdrant dense cosine search (`all-MiniLM-L6-v2`) + `BM25Okapi` sparse keyword search (preserving telecom tokens like `38.300`, `RRC_INACTIVE`, `FR2-2`) merged with **Reciprocal Rank Fusion (RRF)** and reranked by `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Metadata version filtering**: Supports filtering queries by `doc_id`, `version`, or `release`.
- **Citation-grounded QA & abstention** (`app/generator.py`): Returns inline `[doc_id vX.Y | section]` citations and abstains when the top reranker score falls below `MIN_RERANK_SCORE`. Supports pluggable **Gemini API** (when `GEMINI_API_KEY` is set) or zero-cost **extractive** fallback (default when no API key is configured).
- **FastAPI service** (`app/main.py`): `/health`, `/documents`, `/ingest`, `/query`, and interactive OpenAPI docs at `/docs`.

## Architecture
```text
Samsung 6G White Paper PDF (in data/corpus/)
        │
        ▼
pypdf Extraction + Chunker + SHA-256 Manifest  ──(incremental skip/update)──┐
        │                                                                   │
        ▼                                                                   ▼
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

## Manual Evaluation Results ([`data/eval_manual.md`](data/eval_manual.md))

These results are from a **hand-judged** evaluation of 13 questions (10 answerable from the Samsung 6G white paper, 3 out-of-scope NR questions that should be refused).

| Run | Passed | Failed Questions |
|---|---:|---|
| **Paper only** (`data/corpus/` PDF) | **`11 / 13`** | Q5, Q7 |
| **With AI summaries** (PDF + `data/summaries/`) | **`11 / 13`** | Q7, Q13 |

*Note: Any earlier automated scores reported in this repo (from `data/eval_set.jsonl` via `scripts/evaluate.py`) were measured on the **AI-written summaries** (now in `data/summaries/`), not on the Samsung 6G white paper PDF.*

## Limitations
- **Jumbled tables:** Plain `pypdf` extraction does not preserve PDF table layouts, so tabular figures (such as KPI targets) can lose column/row alignment.
- **Question 7 failed:** *"What are the three categories of 6G requirements?"* failed in both the paper-only and paper-plus-summaries runs.
- **Small test set:** The manual evaluation covers only 13 hand-judged questions.
- **No LLM by default:** With `LLM_BACKEND=auto` and no `GEMINI_API_KEY`, the service uses deterministic extractive sentence selection rather than an LLM.

## Quickstart (Windows PowerShell)
```powershell
# 1. Create and activate Python 3.13 virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the Samsung 6G white paper PDF and place it in data/corpus/
#    (A fresh clone/download does not include any PDF because data/corpus/*.pdf is gitignored.)

# 4. Optional: copy .env.example to .env and add GEMINI_API_KEY
copy .env.example .env

# 5. Run tests (uses legacy summaries in data/summaries/)
pytest -v

# 6. Ingest corpus (run twice to see incremental skip!)
python scripts/ingest_sample.py
python scripts/ingest_sample.py

# 7. Optional: run legacy automated evaluation against data/summaries/
python scripts/evaluate.py --output eval_results/neural.json
# (or zero-download offline mode:)
python scripts/evaluate.py --offline --output eval_results/offline.json

# 8. Start FastAPI server (Swagger UI at http://127.0.0.1:8000/docs)
uvicorn app.main:app --reload
```

## Example `/query` Request
```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What peak data rate does 6G target?"}'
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
