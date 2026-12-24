# Telecommunications Standards Retrieval System

A citation-grounded hybrid RAG service currently searching the **Samsung 6G white paper PDF** (*The Next Hyper-Connected Experience for All*), built with **Python 3.13, FastAPI, Qdrant, BM25, Cross-Encoder reranking, and Cloudflare Workers AI**.

> **Corpus note:** The active search corpus in `data/corpus/` contains **only** the Samsung 6G white paper PDF (`The_Next_Hyper-connected_Experience_for_All.pdf`). Because `data/corpus/*.pdf` is excluded from Git, **a fresh download/clone has no PDF** — you must download the Samsung 6G white paper PDF yourself and place it in `data/corpus/` before running ingestion. The older short sample summaries (not official specifications) have been moved to `data/summaries/` for automated tests and the legacy `scripts/evaluate.py` harness; they are not part of the active search corpus.

## Current Setup
- **Embeddings:** Cloudflare Workers AI **`@cf/baai/bge-base-en-v1.5`** (768 dimensions)
- **Answers (LLM):** Cloudflare Workers AI **Llama 3.1 8B** (`@cf/meta/llama-3.1-8b-instruct-fast`)
- **Vector store:** Local **Qdrant** (`storage/qdrant`)

### Required Cloudflare Environment Variables
Set these in your local `.env` (never commit `.env` or share token values):
- `LLM_BACKEND`
- `EMBEDDING_BACKEND`
- `CLOUDFLARE_ACCOUNT_ID`
- `CLOUDFLARE_API_TOKEN`
- `CLOUDFLARE_MODEL`
- `CLOUDFLARE_EMBEDDING_MODEL`
- `CLOUDFLARE_EMBEDDING_DIM`
- `QDRANT_COLLECTION`

## Features
- **Ingestion & chunking** (`app/parsers.py`, `app/ingestion.py`): Uses `pymupdf4llm` for PDFs (preserving Markdown tables, section headings, and superscripts like `10^7` / `10^-7`), `python-docx` for Word specs (`.docx`), plus `.md`/`.txt`. Keeps Markdown tables intact (repeating header rows if oversized) and snaps prose overlaps to word boundaries.
- **Incremental indexing**: Deterministic UUID chunk IDs + atomic SHA-256 `IndexManifest` track the active vector store, collection, embedding backend, model, and dimension. Supports recursive `rglob` loading, add/update/delete sync (never deleting on missing/empty folders or partial load failures).
- **Hybrid retrieval + reranking** (`app/retrieval.py`): Local Qdrant dense cosine search (`@cf/baai/bge-base-en-v1.5`) + `BM25Okapi` sparse keyword search (preserving telecom tokens like `38.300`, `RRC_INACTIVE`, `FR2-2`) merged with **Reciprocal Rank Fusion (RRF)** and reranked by `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Metadata version filtering**: Supports filtering queries by `doc_id`, `version`, or `release`.
- **Citation-grounded QA & abstention** (`app/generator.py`): Prompts the LLM with per-chunk source IDs (`[S1]`, `[S2]`, ...), maps valid IDs to canonical `[doc_id vX.Y | section]` citations, rejects hallucinated IDs, returns only verified cited chunks, and abstains when the top reranker score falls below `MIN_RERANK_SCORE`.
- **FastAPI service** (`app/main.py`): `/health`, `/documents`, `/ingest` (restricted to `corpus_dir`, optional `X-API-Key`), `/query`, and interactive OpenAPI docs at `/docs`.

## Architecture
```text
Samsung 6G White Paper PDF (in data/corpus/)
        │
        ▼
pymupdf4llm / python-docx Parser + Chunker + Atomic Manifest  ──(add/update/delete)──┐
        │                                                                   │
        ▼                                                                   ▼
  Local Qdrant (bge-base-en-v1.5)  +  BM25Okapi (Sparse Keywords)   index_manifest.json
        │                                   │
        └─────────── RRF Fusion ────────────┘
                         │
                         ▼
          Cross-Encoder Reranker (top-K)
                         │
           ┌─────────────┴─────────────┐
           ▼                           ▼
    Below threshold?              Above threshold
    → Abstain cleanly      → Cloudflare Llama 3.1 8B + [doc_id vX.Y | section]
```

## Manual Evaluation Results ([`data/eval_manual.md`](data/eval_manual.md))

These results are all **hand-judged with the same rule** across 13 questions (Q1–Q10 should be answered; Q11–Q13 should be refused).

| Run | Passed | Failed Questions |
|---|---:|---|
| **Sample summaries, no LLM** (short sample summaries + paper) | **`10 / 13`** | Q4, Q7, Q13 |
| **Paper only, no LLM (`pypdf`)** (`data/corpus/` PDF) | **`10 / 13`** | Q4, Q5, Q7 |
| **Paper only, Cloudflare (`pypdf`)** (bge-base-en-v1.5 + Llama 3.1 8B, local Qdrant) | **`12 / 13`** | Q4 |
| **Paper only, Cloudflare (`pymupdf4llm`)** (bge-base-en-v1.5 + Llama 3.1 8B, local Qdrant) | **`13 / 13`** | None |

*Note: Question 4 (*"What connection density should 6G support?"*) was first marked as **Pass** in the earlier `pypdf` runs, then corrected to **Fail** because they showed `107` instead of `10^7`. Switching to `pymupdf4llm` with superscript normalization fixed both `10^7` (Q4) and `10^-7` (Q5).*

*Note: Any earlier automated scores reported in this repo (from `data/eval_set.jsonl` via `scripts/evaluate.py`) were measured on the **short sample summaries (not official specifications)** (now in `data/summaries/`), not on the Samsung 6G white paper PDF.*

## Limitations
- **Small hand-judged test set:** The manual evaluation covers only 13 hand-judged questions on a single white paper (not yet benchmarked on multi-spec 3GPP `.docx` corpora or large hard-negative sets).
- **Scanned/image-only pages:** `pymupdf4llm` logs a warning that `RapidOCR` is not installed, so text embedded only inside raster images/figures is not OCR'd.
- **Earlier `pypdf` extraction flattened tables and superscripts** (e.g., `10^7` → `107`); `pymupdf4llm` is now the default to preserve them.

## Quickstart (Windows PowerShell)
```powershell
# 1. Create and activate Python 3.13 virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the Samsung 6G white paper PDF and place it in data/corpus/
#    (A fresh clone/download does not include any PDF because data/corpus/*.pdf is gitignored.)

# 4. Configure your local .env with the required Cloudflare variables listed above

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
