# Search Corpus

This folder holds the locally downloaded **Samsung 6G white paper PDF** (`The_Next_Hyper-connected_Experience_for_All.pdf`), which is the active search corpus for this service.

- **Not committed to Git:** `data/corpus/*.pdf` is excluded in `.gitignore`, so a fresh clone or download does not contain the PDF. Download the Samsung 6G white paper PDF yourself and place it in this folder before running ingestion (`python scripts/ingest_sample.py` or `POST /ingest`).
- **Short sample summaries (not official specifications):** The older educational Markdown summaries (`ts_38_300_v17.md`, `ts_38_300_v18.md`, `ts_38_331_v17.md`, `ts_23_501_v17.md`, `samsung_6g_vision_v1.md`, `samsung_6g_spectrum_v1.md`) have been moved to `data/summaries/`. They are kept for the automated tests and `scripts/evaluate.py`, and are not part of the active search corpus.

You can also drop additional `.md`, `.txt`, or `.pdf` files into this folder and re-run ingestion to index them.
