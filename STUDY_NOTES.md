# Study Notes — Telecom Standards Retrieval System (Project 1)

Use this guide after **Jan 30** to deeply understand every part of the project you built.

---

## Step 1: Project Setup, Virtual Environments, and Corpus Metadata
- **Why `.venv`?** A virtual environment keeps this project's Python packages isolated from every other project and your global Python install (especially important here because we pinned **Python 3.13** instead of 3.15).
- **Why `doc_id` + `version` metadata matters in telecom RAG:** Standards like 3GPP `TS 38.300` evolve across releases (Rel-17 vs Rel-18). Without version metadata, a RAG system mixes outdated rules with new rules and cites the wrong release.
- **Why `.env.example` exists and `.env` is in `.gitignore`:** API keys never go into GitHub! `.env.example` shows teammates which variables exist without leaking secrets.
- **Interview one-liner:** *"I isolated the environment with Python 3.13, structured the service into ingestion, retrieval, generation, and API layers, and attached document ID and release-version metadata to every standard so answers stay release-accurate."*

*(More sections will be added as we build each step!)*

---

## Step 2: Section-Aware Ingestion & Incremental Indexing (`app/ingestion.py`)
- **Why section-aware chunking instead of blind 500-character cuts?** In technical specs like 3GPP, blindly slicing text cuts a sentence away from its section heading (`2.2 gNB Functional Split`), destroying meaning. Our parser tracks a heading stack and saves `section_path` breadcrumbs (e.g., `2. NG-RAN Architecture > 2.2 gNB Functional Split`) and prefixes every chunk with `doc_id`, `version`, `release`, and `section_path`.
- **Why `chunk_overlap`?** When a single section is longer than `max_chunk_chars` (900 chars), consecutive chunks overlap by 120 chars so answers sitting right across a boundary don't get cut in half.
- **How incremental indexing works:** `IndexManifest` stores a SHA-256 fingerprint (`content_hash`) for every `(doc_id, version)` pair plus its old `chunk_id`s.
  - Brand-new doc/version → `added`
  - Same doc/version, edited text → `updated` (deletes stale chunks, re-embeds only that doc)
  - Unchanged hash → `unchanged` (**skipped**, saving compute & time)
- **Interview one-liner:** *"I built a section-aware Markdown/PDF chunker that preserves heading breadcrumbs and release versions, and uses deterministic UUIDs plus SHA-256 manifest hashing for incremental re-indexing."*

---

## Step 3: Hybrid Retrieval — Qdrant + BM25 + RRF + Cross-Encoder (`app/embeddings.py`, `app/retrieval.py`)
- **Why hybrid search instead of vector search alone?**
  - **Dense (Qdrant):** Understands *meaning* (e.g., "faster cell switching" matches "reduced interruption time").
  - **Sparse (BM25):** Matches *exact telecom codes* (e.g., `TS 38.300`, `RRC_INACTIVE`, `S-NSSAI`, `LTM`, `FR2-2`) where embeddings sometimes miss acronyms.
- **What is Reciprocal Rank Fusion (RRF)?** Because Qdrant cosine scores and BM25 scores are on completely different scales, we combine their **ranks** instead:
  $$\text{RRF}(d) = \sum_{r \in \{\text{dense}, \text{bm25}\}} \frac{1}{k + \text{rank}_r(d)}$$
  Any chunk ranked high by *both* retrievers jumps straight to the top.
- **Why a cross-encoder reranker on top?** Dense & BM25 encode the query and chunk separately (fast, rough). A cross-encoder (`ms-marco-MiniLM-L-6-v2`) reads `(question, chunk)` **together** with full attention (slower, much more accurate!) — so running it only on the top 10 RRF candidates gives the best of both speed and precision.
- **Why `rebuild_bm25_index()` reads from Qdrant:** Guarantees BM25 never falls out of sync after restarts or incremental updates.
- **Interview one-liner:** *"I combined Qdrant dense search and BM25 sparse search using Reciprocal Rank Fusion to capture both semantics and exact 3GPP terminology, then reranked the top candidates with a cross-encoder."*

---

## Step 4: Citation-Grounded Q&A, Abstention, and FastAPI (`app/generator.py`, `app/pipeline.py`, `app/main.py`)
- **Why abstention matters:** In standards engineering, a confident wrong answer is worse than saying "I don't know." `should_abstain()` checks the top reranker score against `min_rerank_score`; if nothing clears the bar, the service returns a clean refusal instead of hallucinating.
- **Why pluggable generation (`gemini` vs `extractive`)?** Leaving `GEMINI_API_KEY` empty runs a zero-cost deterministic extractive selector that pulls the best sentences with exact inline `[doc_id vX.Y | section]` labels. Adding a free Gemini key turns on full synthesis with the same strict citation prompt.
- **FastAPI endpoints:**
  - `GET /health` — quick readiness & index count check
  - `GET /documents` — all indexed specs & versions
  - `POST /ingest` — incremental indexing (shows `added`, `updated`, `skipped_unchanged`)
  - `POST /query` — hybrid RAG query with optional `doc_id`, `version`, `release` filters + `latency_ms` + `retrieval_debug`
  - Auto-generated interactive docs live at **`/docs`** when the server runs!
- **Interview one-liner:** *"I wrapped the pipeline in FastAPI with strict inline citations, a reranker-score abstention gate for unsupported queries, versioned metadata filtering, and pluggable LLM vs. extractive generation."*

---

## Step 5: Evaluation Metrics (`data/eval_set.jsonl`, `scripts/evaluate.py`)
- **Recall@K (`Recall@4`):** Out of all answerable questions, how often did the right `(doc_id, version, section)` show up inside the top 4 retrieved chunks?
- **MRR (Mean Reciprocal Rank):** Rewards putting the right chunk *higher*:
  - Rank 1 → `1.0`, Rank 2 → `0.5`, Rank 3 → `0.33`, Miss → `0.0`
- **Citation Correctness:** Checks that the answer wasn't abstained AND actually includes an inline `[doc_id vX.Y | section]` citation matching the expected standard and release.
- **Abstention Accuracy:** Out of the 3 unanswerable questions (sourdough bread, Instagram, Jupiter's moons), how often did the system properly refuse?
- **False Abstention Rate:** How often did it mistakenly refuse a *real* telecom question? (Measures threshold balance!)
- **P50 / P95 Latency (ms):** P50 is median speed; **P95** tells you the slow-end latency (95% of queries finish faster than this).
- **Interview one-liner:** *"I evaluated retrieval and grounding on a versioned QA + unanswerable test set using Recall@4, MRR, inline citation correctness, abstention accuracy, and P95 latency."*

---

## Step 6: Dockerization, Documentation & Git Hygiene
- **`Dockerfile`:** Packages Python 3.13 slim, installs `requirements.txt`, copies `app/`, `data/`, `scripts/`, and runs `uvicorn app.main:app`.
- **`docker-compose.yml`:** Starts the API with a named volume for persistent Qdrant storage, plus an optional `--profile qdrant-server` service if moving from embedded Qdrant to a dedicated server container.
- **Measured trade-off to remember for interviews:** Upgrading from `offline-hash-384` + lexical reranker to `all-MiniLM-L6-v2` + `ms-marco-MiniLM-L-6-v2` raised **MRR `0.9167 → 0.9444`** and **keyword coverage `0.9167 → 1.0000`**, while **CPU P95 latency rose `1.31 ms → 256.49 ms`**.
