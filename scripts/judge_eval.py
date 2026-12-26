"""LLM-as-a-Judge evaluation harness using an OpenAI-compatible judge endpoint (Inferway).

Scores RAG answers for:
  - faithfulness (1-5): supported strictly by retrieved context
  - answer_correctness (1-5): agrees with the reference answer
  - citation_supported (bool): cited labels match retrieved evidence
  - abstention_correct (bool): correctly refused out-of-corpus questions

Uses httpx directly so no extra OpenAI/LangChain dependency is required.
Reads INFERWAY_API_KEY from the environment or .env.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.generator import generate_answer
from app.pipeline import RAGPipeline

DEFAULT_BASE_URL = "https://api.inferway.ai/v1"
DEFAULT_JUDGE_MODEL = "qwen/qwen4-35b-a3b-uncensored"

JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def load_tspec_questions(path: Path) -> list[dict]:
    raw = path.read_text(encoding="utf-8")
    data = json.loads(re.sub(r",\s*([}\]])", r"\1", raw))
    rows: list[dict] = []
    for qid, item in data.items():
        cat = item.get("category", "")
        m = re.search(r"(\d{2})\.(\d{3})", cat)
        spec_code = f"{m.group(1)}.{m.group(2)}" if m else ""
        ans_raw = str(item.get("answer", ""))
        ans_text = ans_raw.split(":", 1)[1].strip() if ":" in ans_raw else ans_raw.strip()
        rows.append(
            {
                "id": qid,
                "answerable": True,
                "spec_code": spec_code,
                "question": item["question"].strip(),
                "reference_answer": ans_text,
                "explanation": item.get("explanation", "").strip(),
            }
        )
    return rows


def load_teleqna_negatives(path: Path, limit: int = 10) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    neg_markers = ("IEEE 802.15", "IEEE 802.11", "Bluetooth", "DOCSIS", "LoRa", "Sigfox", "ZigBee")
    rows: list[dict] = []
    for qid, item in data.items():
        if item.get("category") != "Standards specifications":
            continue
        q = item.get("question", "")
        if any(m.lower() in q.lower() for m in neg_markers):
            rows.append(
                {
                    "id": qid.replace(" ", "_"),
                    "answerable": False,
                    "spec_code": "",
                    "question": q.strip(),
                    "reference_answer": "ABSTAIN (question is outside the indexed 3GPP corpus)",
                    "explanation": "",
                }
            )
            if len(rows) >= limit:
                break
    return rows


def build_judge_prompt(
    question: str,
    reference_answer: str,
    rag_answer: str,
    context_text: str,
    abstained: bool,
    answerable: bool,
) -> str:
    return (
        "You are a strict RAG evaluation judge for telecommunications standards QA.\n"
        "Evaluate the RAG system's output ONLY against the retrieved context and reference answer.\n"
        "Return ONLY a valid JSON object with these exact keys:\n"
        '  "faithfulness": integer 1-5 (5 = every factual claim is directly supported by retrieved context; 1 = hallucinated/unsupported; if system correctly abstained on an unanswerable question, return 5),\n'
        '  "answer_correctness": integer 1-5 (5 = matches reference answer or correctly abstained when unanswerable; 1 = wrong or missed answer),\n'
        '  "citation_supported": boolean (true if inline citations correspond to the supporting context, or true if correctly abstained with no citations),\n'
        '  "hallucinated": boolean (true if the answer states facts absent from or contradicting the retrieved context),\n'
        '  "reason": short 1-sentence justification.\n\n'
        f"ANSWERABLE_IN_CORPUS: {answerable}\n"
        f"SYSTEM_ABSTAINED: {abstained}\n"
        f"QUESTION: {question}\n"
        f"REFERENCE_ANSWER: {reference_answer}\n"
        f"RETRIEVED_CONTEXT:\n{context_text or '(none)'}\n\n"
        f"RAG_ANSWER:\n{rag_answer}\n\n"
        "JSON:"
    )


def call_judge(
    prompt: str,
    api_key: str,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_JUDGE_MODEL,
    timeout_seconds: float = 90.0,
) -> dict:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 1500,
    }
    resp = httpx.post(
        url,
        headers={"Authorization": f"Bearer {api_key}"},
        json=payload,
        timeout=timeout_seconds,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"Judge API error (HTTP {resp.status_code}): {resp.text[:300]}")
    data = resp.json()
    msg = data["choices"][0]["message"]
    content = str(msg.get("content") or "").strip()
    if not content:
        # Reasoning models may place text in reasoning_content if max_tokens runs out.
        content = str(msg.get("reasoning_content") or "").strip()
    match = JSON_BLOCK_RE.search(content)
    if not match:
        raise ValueError(f"Judge did not return JSON: {content[:200]}")
    parsed = json.loads(match.group(0))
    return {
        "faithfulness": int(parsed.get("faithfulness", 0)),
        "answer_correctness": int(parsed.get("answer_correctness", 0)),
        "citation_supported": bool(parsed.get("citation_supported", False)),
        "hallucinated": bool(parsed.get("hallucinated", False)),
        "reason": str(parsed.get("reason", "")),
    }


def select_stratified(rows: list[dict], limit: int) -> list[dict]:
    """Interleave questions evenly across 3GPP specs before slicing."""
    by_spec: dict[str, list[dict]] = {}
    for row in rows:
        by_spec.setdefault(row.get("spec_code", ""), []).append(row)
    ordered_specs = sorted(by_spec)
    selected: list[dict] = []
    idx = 0
    while len(selected) < limit:
        added_any = False
        for spec in ordered_specs:
            bucket = by_spec[spec]
            if idx < len(bucket):
                selected.append(bucket[idx])
                added_any = True
                if len(selected) >= limit:
                    break
        if not added_any:
            break
        idx += 1
    return selected


def main(argv: Optional[list[str]] = None) -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Run Inferway LLM-as-a-Judge on RAG outputs.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--corpus-dir", default="data/raw/hf/tspec_corpus")
    parser.add_argument("--qdrant-path", default="storage/qdrant_hf20")
    parser.add_argument("--manifest-path", default="storage/index_manifest_hf20.json")
    parser.add_argument("--collection", default="telecom_hf20_local")
    parser.add_argument("--embedding-backend", default="local")
    parser.add_argument("--llm-backend", default="cloudflare", help="RAG answer generator: cloudflare, gemini, or extractive")
    parser.add_argument("--eval-tspec", default="data/raw/hf/tspec_meta/Q-small/Sampled_3GPP_TR_Questions.json")
    parser.add_argument("--eval-teleqna", default="data/raw/hf/teleqna/TeleQnA.json")
    parser.add_argument("--num-answerable", type=int, default=20)
    parser.add_argument("--num-negatives", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--output", default="eval_results/hf20_llm_judge.json")
    args = parser.parse_args(argv)

    api_key = os.environ.get("INFERWAY_API_KEY", "").strip()
    if not api_key:
        raise SystemExit(
            "INFERWAY_API_KEY is not set. Add it to your local .env or shell environment "
            "and re-run scripts/judge_eval.py."
        )

    rows = select_stratified(
        load_tspec_questions(ROOT / args.eval_tspec), limit=args.num_answerable
    )
    rows.extend(load_teleqna_negatives(ROOT / args.eval_teleqna, limit=args.num_negatives))

    cfg = Settings(
        corpus_dir=ROOT / args.corpus_dir,
        qdrant_path=ROOT / args.qdrant_path,
        qdrant_url="",
        index_manifest_path=ROOT / args.manifest_path,
        qdrant_collection=args.collection,
        embedding_backend=args.embedding_backend,
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        use_offline_embedder=False,
        llm_backend=args.llm_backend,
    )
    pipeline = RAGPipeline(config=cfg)
    details: list[dict] = []
    try:
        for idx, row in enumerate(rows, start=1):
            import time

            t0 = time.perf_counter()
            retrieved = pipeline.retriever.search(
                query=row["question"],
                top_k_dense=cfg.top_k_dense,
                top_k_bm25=cfg.top_k_bm25,
                top_k_fused=cfg.top_k_fused,
                top_k_final=args.top_k,
            )
            answer, abstained, citations, backend_used = generate_answer(
                question=row["question"],
                retrieved=retrieved,
                min_rerank_score=cfg.min_rerank_score,
                llm_backend=cfg.llm_backend,
                gemini_api_key=cfg.gemini_api_key,
                gemini_model=cfg.gemini_model,
                cloudflare_account_id=cfg.cloudflare_account_id,
                cloudflare_api_token=cfg.cloudflare_api_token,
                cloudflare_model=cfg.cloudflare_model,
                timeout_seconds=cfg.llm_timeout_seconds,
            )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            # Pass the exact full chunk texts given to the generator so the judge
            # does not falsely mark details beyond the 240-char UI snippet as hallucinated.
            ctx_text = "\n\n".join(item.chunk.text for item in retrieved) if not abstained else ""
            prompt = build_judge_prompt(
                question=row["question"],
                reference_answer=row["reference_answer"],
                rag_answer=answer,
                context_text=ctx_text,
                abstained=abstained,
                answerable=row["answerable"],
            )
            try:
                verdict = call_judge(
                    prompt=prompt,
                    api_key=api_key,
                    base_url=args.base_url,
                    model=args.judge_model,
                )
            except Exception as exc:
                verdict = {
                    "faithfulness": 0,
                    "answer_correctness": 0,
                    "citation_supported": False,
                    "hallucinated": False,
                    "reason": f"judge_error: {exc.__class__.__name__}: {str(exc)[:140]}",
                    "judge_error": True,
                }
            entry = {
                "id": row["id"],
                "answerable": row["answerable"],
                "spec": row["spec_code"],
                "abstained": abstained,
                "backend_used": backend_used,
                "latency_ms": latency_ms,
                **verdict,
            }
            details.append(entry)
            print(
                f"[{idx}/{len(rows)}] {row['id']} faith={verdict['faithfulness']}/5 "
                f"corr={verdict['answer_correctness']}/5 hallu={verdict['hallucinated']} "
                f"abstained={abstained}"
            )
    finally:
        pipeline.close()

    scored = [d for d in details if not d.get("judge_error")]
    ans_rows = [d for d in scored if d["answerable"]]
    neg_rows = [d for d in scored if not d["answerable"]]
    avg = lambda items, k: round(sum(x[k] for x in items) / max(len(items), 1), 3)

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "judge_base_url": args.base_url,
        "judge_model": args.judge_model,
        "rag_generator": args.llm_backend,
        "collection": args.collection,
        "num_answerable": len(ans_rows),
        "num_negatives": len(neg_rows),
        "judge_errors": len(details) - len(scored),
        "avg_faithfulness_all": avg(scored, "faithfulness"),
        "avg_correctness_answerable": avg(ans_rows, "answer_correctness"),
        "citation_supported_rate": round(sum(1 for d in scored if d["citation_supported"]) / max(len(scored), 1), 4),
        "hallucination_rate": round(sum(1 for d in scored if d["hallucinated"]) / max(len(scored), 1), 4),
        "negative_abstention_accuracy": round(sum(1 for d in neg_rows if d["abstained"]) / max(len(neg_rows), 1), 4),
        "false_abstention_rate": round(sum(1 for d in ans_rows if d["abstained"]) / max(len(ans_rows), 1), 4),
    }

    out_path = ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"summary": summary, "details": details}, indent=2), encoding="utf-8")
    print("\n=== LLM-as-a-Judge Summary ===")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved report to {out_path}")


if __name__ == "__main__":
    main()
