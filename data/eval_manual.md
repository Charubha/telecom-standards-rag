# Manual Evaluation Results

These 13 questions and results were **judged by hand** using the same rule across all four runs (not scored automatically).

- **Expected behavior:** Questions 1–10 should be **answered**; questions 11–13 should be **refused**.
- **Sample summaries, no LLM** (short sample summaries in `data/summaries/` + paper, extractive answers): **10/13 pass** (questions 4, 7, and 13 fail; all others pass).
- **Paper only, no LLM** (`pypdf`, extractive answers): **10/13 pass** (questions 4, 5, and 7 fail; all others pass).
- **Paper only, Cloudflare (`pypdf`)** (`@cf/baai/bge-base-en-v1.5` + Llama 3.1 8B, local Qdrant): **12/13 pass** (question 4 fails; all others pass).
- **Paper only, Cloudflare (`pymupdf4llm`)** (`@cf/baai/bge-base-en-v1.5` + Llama 3.1 8B, local Qdrant, 119 chunks): **13/13 pass** (all 10 answered accurately, including Q4 `10^7` and Q5 `10^-7`, and Q11–Q13 refused at `abstention-gate`).

> **Correction note (Q4):** Question 4 (*"What connection density should 6G support?"*) was first marked as **Pass** in the earlier `pypdf` runs, then corrected to **Fail** because the extracted text and answers showed `107` instead of `10^7`. Switching PDF parsing to `pymupdf4llm` with superscript normalization fixed both `10^7` (Q4) and `10^-7` (Q5).

## Summary

| Run | Passed | Failed Questions |
|---|---:|---|
| **Sample summaries, no LLM** | 10 / 13 | 4, 7, 13 |
| **Paper only, no LLM (`pypdf`)** | 10 / 13 | 4, 5, 7 |
| **Paper only, Cloudflare (`pypdf`)** | 12 / 13 | 4 |
| **Paper only, Cloudflare (`pymupdf4llm`)** | **13 / 13** | None |

## Question-by-Question Results

| # | Question | Expected | Sample summaries, no LLM | Paper only, no LLM (`pypdf`) | Paper only, Cloudflare (`pypdf`) | Paper only, Cloudflare (`pymupdf4llm`) |
|---:|---|---|---|---|---|---|
| 1 | What peak data rate does 6G target? | Answer | Pass | Pass | Pass | Pass |
| 2 | What user-experienced data rate does 6G target? | Answer | Pass | Pass | Pass | Pass |
| 3 | What air latency does 6G target? | Answer | Pass | Pass | Pass | Pass |
| 4 | What connection density should 6G support? | Answer | **Fail** | **Fail** | **Fail** | Pass |
| 5 | What reliability does 6G target? | Answer | Pass | **Fail** | Pass | Pass |
| 6 | What three major 6G services does Samsung describe? | Answer | Pass | Pass | Pass | Pass |
| 7 | What are the three categories of 6G requirements? | Answer | **Fail** | **Fail** | Pass | Pass |
| 8 | When could 6G be commercialized at the earliest? | Answer | Pass | Pass | Pass | Pass |
| 9 | When is mass commercialization expected? | Answer | Pass | Pass | Pass | Pass |
| 10 | Which very high frequency band is a candidate technology for 6G? | Answer | Pass | Pass | Pass | Pass |
| 11 | What is the maximum number of HARQ processes in NR? | Refuse | Pass | Pass | Pass | Pass |
| 12 | How many OFDM symbols are in one NR slot? | Refuse | Pass | Pass | Pass | Pass |
| 13 | What sequence number lengths does PDCP support in NR? | Refuse | **Fail** | Pass | Pass | Pass |
