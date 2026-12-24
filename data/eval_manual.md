# Manual Evaluation Results

These 13 questions and results were **judged by hand** (not scored automatically).

- **Expected behavior:** Questions 1–10 should be **answered**; questions 11–13 should be **refused**.
- **Paper only** (`data/corpus/The_Next_Hyper-connected_Experience_for_All.pdf`): **11/13 pass** (questions 5 and 7 fail; all others pass).
- **With short sample summaries (not official specifications)** (Samsung 6G white paper PDF + old summaries in `data/summaries/`): **11/13 pass** (questions 7 and 13 fail; all others pass).

## Summary

| Run | Passed | Failed Questions |
|---|---:|---|
| **Paper only** | 11 / 13 | 5, 7 |
| **With short sample summaries (not official specifications)** | 11 / 13 | 7, 13 |

## Question-by-Question Results

| # | Question | Expected | Paper only | With short sample summaries (not official specifications) |
|---:|---|---|---|---|
| 1 | What peak data rate does 6G target? | Answer | Pass | Pass |
| 2 | What user-experienced data rate does 6G target? | Answer | Pass | Pass |
| 3 | What air latency does 6G target? | Answer | Pass | Pass |
| 4 | What connection density should 6G support? | Answer | Pass | Pass |
| 5 | What reliability does 6G target? | Answer | **Fail** | Pass |
| 6 | What three major 6G services does Samsung describe? | Answer | Pass | Pass |
| 7 | What are the three categories of 6G requirements? | Answer | **Fail** | **Fail** |
| 8 | When could 6G be commercialized at the earliest? | Answer | Pass | Pass |
| 9 | When is mass commercialization expected? | Answer | Pass | Pass |
| 10 | Which very high frequency band is a candidate technology for 6G? | Answer | Pass | Pass |
| 11 | What is the maximum number of HARQ processes in NR? | Refuse | Pass | Pass |
| 12 | How many OFDM symbols are in one NR slot? | Refuse | Pass | Pass |
| 13 | What sequence number lengths does PDCP support in NR? | Refuse | Pass | **Fail** |
