# Manual Evaluation Results

These 13 questions and results were **judged by hand** using the same rule across all three runs (not scored automatically).

- **Expected behavior:** Questions 1–10 should be **answered**; questions 11–13 should be **refused**.
- **Sample summaries, no LLM** (short sample summaries in `data/summaries/` + paper, extractive answers): **10/13 pass** (questions 4, 7, and 13 fail; all others pass).
- **Paper only, no LLM** (`data/corpus/The_Next_Hyper-connected_Experience_for_All.pdf`, extractive answers): **10/13 pass** (questions 4, 5, and 7 fail; all others pass).
- **Paper only, Cloudflare** (`data/corpus/The_Next_Hyper-connected_Experience_for_All.pdf`, Cloudflare `@cf/baai/bge-base-en-v1.5` embeddings + Llama 3.1 8B `@cf/meta/llama-3.1-8b-instruct-fast` answers, local Qdrant): **12/13 pass** (question 4 fails; all others pass).

> **Correction note (Q4):** Question 4 (*"What connection density should 6G support?"*) was first marked as **Pass** in the earlier runs, then corrected to **Fail** because the extracted text and answers showed `107` instead of `10^7`.

## Summary

| Run | Passed | Failed Questions |
|---|---:|---|
| **Sample summaries, no LLM** | 10 / 13 | 4, 7, 13 |
| **Paper only, no LLM** | 10 / 13 | 4, 5, 7 |
| **Paper only, Cloudflare** | 12 / 13 | 4 |

## Question-by-Question Results

| # | Question | Expected | Sample summaries, no LLM | Paper only, no LLM | Paper only, Cloudflare |
|---:|---|---|---|---|---|
| 1 | What peak data rate does 6G target? | Answer | Pass | Pass | Pass |
| 2 | What user-experienced data rate does 6G target? | Answer | Pass | Pass | Pass |
| 3 | What air latency does 6G target? | Answer | Pass | Pass | Pass |
| 4 | What connection density should 6G support? | Answer | **Fail** | **Fail** | **Fail** |
| 5 | What reliability does 6G target? | Answer | Pass | **Fail** | Pass |
| 6 | What three major 6G services does Samsung describe? | Answer | Pass | Pass | Pass |
| 7 | What are the three categories of 6G requirements? | Answer | **Fail** | **Fail** | Pass |
| 8 | When could 6G be commercialized at the earliest? | Answer | Pass | Pass | Pass |
| 9 | When is mass commercialization expected? | Answer | Pass | Pass | Pass |
| 10 | Which very high frequency band is a candidate technology for 6G? | Answer | Pass | Pass | Pass |
| 11 | What is the maximum number of HARQ processes in NR? | Refuse | Pass | Pass | Pass |
| 12 | How many OFDM symbols are in one NR slot? | Refuse | Pass | Pass | Pass |
| 13 | What sequence number lengths does PDCP support in NR? | Refuse | **Fail** | Pass | Pass |
