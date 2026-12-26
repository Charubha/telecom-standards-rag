# Telecom Standards RAG

Citation-grounded hybrid retrieval and question answering over telecommunications specifications (3GPP TS/TR releases and 6G research papers). Built with **Python 3.13**, **FastAPI**, **Qdrant / Weaviate Cloud**, **BM25Okapi**, **Cross-Encoder reranking**, **Cloudflare Workers AI**, and a minimalist monochrome chat UI served at `/`.

- **Documentation (GitHub Pages):** https://charubha.github.io/telecom-standards-rag/
- **Repository:** https://github.com/Charubha/telecom-standards-rag

![Telecom Standards RAG Architecture](docs/architecture.jpg)

<p align="center">
  <img src="site/assets/icons/python.svg" width="22" alt="Python" title="Python 3.13" />&nbsp;&nbsp;
  <img src="site/assets/icons/fastapi.svg" width="22" alt="FastAPI" title="FastAPI" />&nbsp;&nbsp;
  <img src="site/assets/icons/pydantic.svg" width="22" alt="Pydantic" title="Pydantic v2" />&nbsp;&nbsp;
  <img src="site/assets/icons/cloudflare.svg" width="22" alt="Cloudflare" title="Cloudflare Workers AI" />&nbsp;&nbsp;
  <img src="site/assets/icons/meta.svg" width="22" alt="Meta Llama" title="Llama 3.1 8B" />&nbsp;&nbsp;
  <img src="site/assets/icons/qdrant.svg" width="22" alt="Qdrant" title="Qdrant" />&nbsp;&nbsp;
  <img src="site/assets/icons/weaviate.svg" width="22" alt="Weaviate" title="Weaviate Cloud" />&nbsp;&nbsp;
  <img src="site/assets/icons/huggingface.svg" width="22" alt="Hugging Face" title="Hugging Face" />&nbsp;&nbsp;
  <img src="site/assets/icons/googlegemini.svg" width="22" alt="Google Gemini" title="Gemini 2.5 Flash" />&nbsp;&nbsp;
  <img src="site/assets/icons/inferway.svg" width="22" alt="Inferway" title="Inferway Judge Gateway" />&nbsp;&nbsp;
  <img src="site/assets/icons/qwen.svg" width="22" alt="Qwen" title="Qwen 4 35B Judge" />&nbsp;&nbsp;
  <img src="site/assets/icons/docker.svg" width="22" alt="Docker" title="Docker" />&nbsp;&nbsp;
  <img src="site/assets/icons/pytest.svg" width="22" alt="pytest" title="pytest" />&nbsp;&nbsp;
  <img src="site/assets/icons/githubactions.svg" width="22" alt="GitHub Actions" title="GitHub Actions & Pages" />
</p>

---

## Why This Pipeline Exists

Standard naive RAG fails quickly on 3GPP specifications for predictable reasons:

- **Tables lose column headers** when split mid-chunk (turning values like `1200 km/h` or `0.2 m` into ambiguous numbers disconnected from `GEO` vs. `LEO-600`).
- **Pandoc/Markdown specs omit ATX `#` headings**, using Setext (`===` / `---`) and standalone `Annex A:` lines, which breaks section-level citation labels.
- **Scientific notation collapses** under basic PDF extractors (`10^7` becomes `107`, `10^-7` becomes `107`).
- **Generic dense search misses exact telecom identifiers** (`38.300`, `RRC_INACTIVE`, `FR2-2`, `Rel-18`).

Each stage of this repo directly addresses one of those failure modes, and every change is measured with deterministic retrieval metrics and an LLM-as-a-Judge benchmark.

---

## Architecture & Tech Stack

| Layer | Implementation |
|---|---|
| **API & UI** | FastAPI (`app/main.py`), Uvicorn, Pydantic v2, single-file monochrome chat UI (`app/static/index.html` at `/`), OpenAPI docs at `/docs` |
| **Parsing** | `pymupdf4llm` for PDFs (preserves tables and `10^7`/`10^-7` superscripts), `python-docx` for `.docx` reading order, Markdown/TXT |
| **Chunking** | `app/ingestion.py` — ATX + Setext + `Annex` headings, Pandoc ASCII grid-table flattening, repeated `Table ...:` captions and column headers, LaTeX brace-aware cell joining (`d_{2D}`), multi-part 3GPP filename parsing (`36777-f00_1` -> `3GPP-TS-36.777-PART1`) |
| **Incremental Indexing** | Deterministic UUIDv5 chunk IDs + atomic SHA-256 `IndexManifest` tracking store backend, endpoint, collection, embedding model, and dimension |
| **Embeddings** | Cloudflare Workers AI `@cf/baai/bge-base-en-v1.5` (768-d) or local `sentence-transformers/all-MiniLM-L6-v2` (384-d); deterministic `OfflineHashEmbedder` for unit tests |
| **Vector Store** | **Qdrant** (local disk or remote server, default) or **Weaviate Cloud** (`app/vector_store.py`, `Tokenization.FIELD` exact filtering on `doc_id`, `version`, `release`) |
| **Hybrid Retrieval** | Dense cosine search (`top_k_dense=12`) + `BM25Okapi` with telecom-aware tokenizer (`top_k_bm25=12`) -> Reciprocal Rank Fusion (`top_k_fused=16`, `RRF_K=60`) -> `cross-encoder/ms-marco-MiniLM-L-6-v2` reranker (`top_k_final=6`) |
| **Generation & Safety** | Abstention gate (`MIN_RERANK_SCORE=0.15`), Cloudflare `@cf/meta/llama-3.1-8b-instruct-fast` (optional `gemini-2.5-flash` or extractive fallback), short `[S1..Sn]` prompt IDs resolved to verified canonical `[doc_id vX | section]` citations |
| **Evaluation** | Retrieval harness (`scripts/evaluate.py`) + OpenAI-compatible LLM-as-a-Judge (`scripts/judge_eval.py`, tested with Inferway `qwen/qwen4-35b-a3b-uncensored`, `temperature=0`) |
| **Testing & Packaging** | `pytest` (**50 / 50 passing**), `Dockerfile` (`python:3.13-slim`), `docker-compose.yml` |

---

## Corpora & Benchmarks

Raw PDFs, downloaded 3GPP archives, vector stores, and `.env` are gitignored so credentials and large binaries are never committed.

| Corpus | Location | Details |
|---|---|---|
| **Samsung 6G white paper** | `data/corpus/` | *The Next Hyper-Connected Experience for All* (PDF, 119 chunks when indexed via `pymupdf4llm`). Download locally into `data/corpus/`. |
| **Official 3GPP `.docx` specs** | `data/raw/3gpp/` | TS `23.501` Rel-17, TS `38.300` Rel-17 & Rel-18, TS `38.331` Rel-17 (10,300 chunks in local `storage/qdrant_3gpp`). Download via `scripts/download_datasets.py`. |
| **TSpec-LLM Markdown specs** | `data/raw/hf/tspec_corpus/` | 20 small Rel-15–18 specs (2.83 MB total) from `rasoul-nikbakht/TSpec-LLM`, including TR `36.777`, `38.811`, `38.821`, `38.901`. |
| **Evaluation sets** | `data/raw/hf/`, `data/benchmarks/` | `TSpec-LLM` Q-small (100 questions), `TeleQnA` (out-of-corpus negatives), `data/benchmarks/3gpp_eval_v1.jsonl` (15), `data/benchmarks/telecom_eval_v1.jsonl` (18). |
| **Test summaries** | `data/summaries/` | 6 short educational Markdown summaries kept exclusively for automated unit/API tests (`pytest`) and legacy `scripts/evaluate.py`. |

---

## Evaluation Results

### 1. LLM-as-a-Judge on Real 3GPP Specs (`TSpec-LLM` + `TeleQnA`)

20 stratified answerable questions (5 each from TR `36.777`, `38.811`, `38.821`, `38.901`) + 5 out-of-corpus `TeleQnA` negatives. Answers generated by Cloudflare Llama 3.1 8B; judged by Inferway `qwen/qwen4-35b-a3b-uncensored` (`temperature=0`, full retrieved chunk text passed to the judge).

| Metric | Before (v1: naive tables, `top_k=4`) | After (v2: grid tables + Setext/Annex headings, `top_k=6`) | Change |
|---|---:|---:|---:|
| **Indexed chunks / ingest time** | `7,495` (`367s`) | **`3,273`** (`190s`) | **−56% chunks, 1.9× faster** |
| **Hallucination rate** | `4.0%` (1/25) | **`0.0%` (0/25)** | **−4.0 pts** |
| **Avg faithfulness** (all 25) | `4.72 / 5` | **`4.88 / 5`** | **+0.16** |
| **Avg correctness** (20 answerable) | `3.70 / 5` | **`4.20 / 5`** | **+0.50** |
| **False abstention rate** | `30.0%` (6/20) | **`10.0%` (2/20)** | **−20.0 pts** |
| **Negative abstention accuracy** | `100.0%` (5/5) | **`100.0%` (5/5)** | Maintained |
| **Citation supported rate** | `100.0%` (25/25) | **`100.0%` (25/25)** | Maintained |

Specific failures resolved by the v2 chunker:

- **`question_2`** (`TimeToTrigger = 160 ms`, TR 36.777): abstained `2/5` -> **`5/5`** (fixed by `Annex` heading + ASCII grid-table flattening).
- **`question_11`** (`GEO-Set 1 = 35 786 km`, TR 38.821): abstained `2/5` -> **`5/5`** (fixed by Setext heading + `top_k=6`).
- **`question_15`** (`GEO UE motion = 1200 km/h`, TR 38.821): hallucinated `1/5` -> **`5/5`** (fixed by repeating `GEO` vs `LEO` column header row).
- **`question_13`** (`InF-SL` formula, TR 38.901): missing formula `2/5` -> **`5/5`** (fixed by LaTeX brace-aware cell joining).

Full 100-question retrieval sweep on the 20-spec index (`all-MiniLM-L6-v2` + `ms-marco-MiniLM-L-6-v2`, `top_k=4`, extractive baseline): **98.0% Spec Recall@4**, **0.950 MRR**, **96.0% citation spec correctness**, **100.0% negative abstention** (20/20 `TeleQnA` IEEE/Bluetooth/ZigBee questions refused).

### 2. Samsung 6G White Paper Manual Eval ([`data/eval_manual.md`](data/eval_manual.md))

| Run | Passed | Failed Questions |
|---|---:|---|
| Sample summaries, no LLM | `10 / 13` | Q4, Q7, Q13 |
| Paper only, no LLM (`pypdf`) | `10 / 13` | Q4, Q5, Q7 |
| Paper only, Cloudflare (`pypdf`) | `12 / 13` | Q4 (`107` instead of `10^7`) |
| Paper only, Cloudflare (`pymupdf4llm`) | **`13 / 13`** | None |

---

## Quickstart (Windows PowerShell)

```powershell
# 1. Create and activate Python 3.13 virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Copy env template and fill in your credentials (never commit .env)
Copy-Item .env.example .env

# 4. Run the test suite (50 tests, runs offline)
pytest -q

# 5. Download official 3GPP specs (optional)
python scripts/download_datasets.py --specs 38.300:17 38.300:18 38.331:17 23.501:17

# 6. Ingest corpus (re-run to verify incremental skip)
python scripts/ingest_sample.py
python scripts/ingest_sample.py

# 7. Start FastAPI + monochrome chat UI
uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000/** for the chat interface, or **http://127.0.0.1:8000/docs** for interactive OpenAPI documentation.

### Switching to Weaviate Cloud

Set in `.env` (leave empty to keep local Qdrant):

```env
VECTOR_BACKEND=weaviate
WEAVIATE_URL=https://<your-cluster>.weaviate.cloud
WEAVIATE_API_KEY=<your-api-key>
WEAVIATE_COLLECTION=TelecomStandards
```

---

## Provider Setup Guide

All keys live in your local, gitignored `.env` (never commit `.env`). Copy `.env.example` and configure only the providers you want to enable:

| Icon | Provider | Role | Setup Steps | Required `.env` Variables |
|---|---|---|---|---|
| <img src="site/assets/icons/cloudflare.svg" width="20" alt="Cloudflare" /> | **Cloudflare Workers AI** | Default LLM (`Llama 3.1 8B`) + 768-d embeddings (`bge-base-en-v1.5`) | 1. Copy Account ID from Cloudflare Dashboard. 2. Create API Token with **Workers AI: Read & Edit**. 3. Use a fresh `QDRANT_COLLECTION` for 768-d vectors. | `LLM_BACKEND=cloudflare`, `EMBEDDING_BACKEND=cloudflare`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_MODEL`, `CLOUDFLARE_EMBEDDING_MODEL`, `CLOUDFLARE_EMBEDDING_DIM` |
| <img src="site/assets/icons/qdrant.svg" width="20" alt="Qdrant" /> | **Qdrant** | Default vector store (local disk or remote server) | Local mode requires no keys (`storage/qdrant`). For server mode run `docker compose --profile qdrant-server up -d` or use Qdrant Cloud. | `VECTOR_BACKEND=qdrant`, `QDRANT_PATH`, `QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_COLLECTION` |
| <img src="site/assets/icons/weaviate.svg" width="20" alt="Weaviate" /> | **Weaviate Cloud** | Optional managed vector store (BYO vectors) | 1. Create a Sandbox/Serverless cluster in Weaviate Cloud Console. 2. Copy cluster URL and Admin API key. 3. Re-ingest—collection auto-creates with `Tokenization.FIELD` metadata filters and tier-default index (`hfresh`). | `VECTOR_BACKEND=weaviate`, `WEAVIATE_URL`, `WEAVIATE_API_KEY`, `WEAVIATE_COLLECTION` |
| <img src="site/assets/icons/huggingface.svg" width="20" alt="Hugging Face" /> | **Hugging Face** | `TSpec-LLM` / `TeleQnA` datasets + local embedding/reranker models | Create a **Read** token in Settings -> Access Tokens; pass transiently via `$env:HF_TOKEN` when downloading. Run offline afterward with `HF_HUB_OFFLINE=1`. | `EMBEDDING_BACKEND=local`, `EMBEDDING_MODEL`, `RERANKER_MODEL` |
| <img src="site/assets/icons/inferway.svg" width="20" alt="Inferway" /> <img src="site/assets/icons/qwen.svg" width="20" alt="Qwen" /> | **Inferway + Qwen** | LLM-as-a-Judge evaluation (`qwen/qwen4-35b-a3b-uncensored`) | Create an API key in Inferway. `scripts/judge_eval.py` calls `/v1/chat/completions` with `temperature=0` and `max_tokens=1500` (fits reasoning tokens). | `INFERWAY_API_KEY` |
| <img src="site/assets/icons/googlegemini.svg" width="20" alt="Google Gemini" /> | **Google Gemini** | Optional fallback LLM (`gemini-2.5-flash`) | Create a key in Google AI Studio. Set `LLM_BACKEND=gemini` or leave `auto` (Cloudflare -> Gemini -> extractive). | `GEMINI_API_KEY`, `GEMINI_MODEL` |
| <img src="site/assets/icons/githubactions.svg" width="20" alt="GitHub Actions" /> | **GitHub Pages** | Auto-deployed static documentation site | Push to `main`, then enable **Settings -> Pages -> Build and deployment -> Source: GitHub Actions**. | None (uses built-in `GITHUB_TOKEN` + OIDC) |

### Running LLM-as-a-Judge

Requires `INFERWAY_API_KEY` in `.env` (or override `--base-url` and `--judge-model` for any OpenAI-compatible judge):

```powershell
python scripts/judge_eval.py `
  --qdrant-path storage/qdrant_hf20_v2 `
  --manifest-path storage/index_manifest_hf20_v2.json `
  --collection telecom_hf20_v2 `
  --llm-backend cloudflare `
  --num-answerable 20 `
  --num-negatives 5 `
  --top-k 6 `
  --output eval_results/hf20_v2_llm_judge.json
```

### Docker

```bash
docker compose up --build
# Optional standalone Qdrant server instead of embedded local disk:
docker compose --profile qdrant-server up --build
```

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Minimalist monochrome chat UI (light/dark toggle, scope filters, source drawer, retrieval trace) |
| `GET` | `/health` | Active vector backend, collection, document/chunk counts, LLM & embedding model |
| `GET` | `/documents` | Indexed documents with `doc_id`, `version`, `release`, and chunk count |
| `POST` | `/ingest` | Incremental ingest scoped to `corpus_dir` (protected by optional `X-API-Key` if `INGEST_API_KEY` is set) |
| `POST` | `/query` | Hybrid search + rerank + grounded QA with `doc_id` / `version` / `release` / `top_k` filters |

Example:

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the satellite altitude for GEO-Set 1?", "release": "Rel-16", "top_k": 6}'
```

---

## GitHub Pages Auto-Deployment

Static documentation lives in [`site/`](site/) and auto-deploys on every push to `main` via [`.github/workflows/pages.yml`](.github/workflows/pages.yml).

To enable it once on GitHub: **Repository Settings -> Pages -> Build and deployment -> Source: GitHub Actions**.

Note: GitHub Pages serves static documentation only. The Python FastAPI backend and chat UI run locally, in Docker, or on a container host.

---

## Known Limitations

- **No OCR for raster images:** `pymupdf4llm` skips text embedded inside figures or scanned pages unless `RapidOCR` is installed.
- **In-memory BM25 rebuild on startup:** `HybridRetriever.rebuild_bm25_index()` scrolls all chunk payloads from the vector store on boot (fast at ~10k chunks; would need a persistent sparse index at multi-million-chunk scale).
- **Single-turn QA:** No query rewriting or multi-turn conversation memory yet.
- **Judge sample size:** The LLM-as-a-Judge before/after comparison covers 25 stratified questions (20 answerable + 5 negatives). Running `--num-answerable 100 --num-negatives 20` gives tighter variance estimates.
- **Two remaining answerable abstentions** in `hf20_v2` (`question_16`, `question_24`), both inside dense numeric table slices where `ms-marco-MiniLM` favors prose over compact rows.
