"""Citation-grounded answer generation with abstention (Cloudflare, Gemini, + extractive fallback)."""

from __future__ import annotations

import re

import httpx

from app.cloudflare import CloudflareAPIError, post_cloudflare_json
from app.retrieval import tokenize
from app.schemas import Citation, RetrievedChunk

ABSTENTION_MESSAGE = (
    "I cannot answer this question based on the indexed telecommunications standards documents."
)

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def should_abstain(retrieved: list[RetrievedChunk], min_rerank_score: float) -> bool:
    """Abstain when no chunk passes the minimum reranker relevance threshold."""
    if not retrieved:
        return True
    top_score = max(item.rerank_score for item in retrieved)
    return top_score < min_rerank_score


def _chunk_body(text: str) -> str:
    """Strip the prepended metadata header line so snippets and answers read cleanly."""
    parts = text.split("\n", 1)
    return parts[1].strip() if len(parts) == 2 else text.strip()


def build_citations(retrieved: list[RetrievedChunk], max_snippet_chars: int = 240) -> list[Citation]:
    citations: list[Citation] = []
    for item in retrieved:
        body = _chunk_body(item.chunk.text).replace("\n", " ")
        snippet = body if len(body) <= max_snippet_chars else body[: max_snippet_chars - 3] + "..."
        citations.append(
            Citation(
                label=item.chunk.citation_label,
                doc_id=item.chunk.doc_id,
                version=item.chunk.version,
                release=item.chunk.release,
                section_path=item.chunk.section_path,
                snippet=snippet,
                rerank_score=round(item.rerank_score, 4),
            )
        )
    return citations


def filter_used_citations(answer: str, citations: list[Citation]) -> list[Citation]:
    """Return only citations whose exact label appears in the answer text."""
    return [cit for cit in citations if cit.label in answer]


def generate_extractive(question: str, retrieved: list[RetrievedChunk]) -> str:
    """Deterministic, zero-cost grounded answer selecting the best matching sentences."""
    q_tokens = set(tokenize(question))
    scored_sentences: list[tuple[float, str, str]] = []

    for rank, item in enumerate(retrieved):
        body = _chunk_body(item.chunk.text)
        label = item.chunk.citation_label
        for sentence in SENTENCE_SPLIT_RE.split(body.replace("\n", " ")):
            s_clean = sentence.strip()
            if len(s_clean) < 20:
                continue
            s_tokens = set(tokenize(s_clean))
            overlap = len(q_tokens & s_tokens) / max(len(q_tokens), 1)
            # Combine token overlap with the chunk's reranker score and mild rank bonus.
            score = (0.65 * overlap) + (0.35 * item.rerank_score) - (0.02 * rank)
            scored_sentences.append((score, s_clean, label))

    if not scored_sentences:
        top = retrieved[0]
        return f"{_chunk_body(top.chunk.text)} {top.chunk.citation_label}"

    scored_sentences.sort(key=lambda t: t[0], reverse=True)
    selected: list[str] = []
    seen_labels: set[str] = set()
    used_sentences: set[str] = set()

    for _, sentence, label in scored_sentences:
        if sentence in used_sentences:
            continue
        used_sentences.add(sentence)
        selected.append(f"{sentence} {label}")
        seen_labels.add(label)
        if len(selected) >= 3:
            break

    return " ".join(selected)


def _build_grounding_prompt(question: str, retrieved: list[RetrievedChunk]) -> str:
    context_blocks = []
    for item in retrieved:
        context_blocks.append(
            f"SOURCE {item.chunk.citation_label}:\n{_chunk_body(item.chunk.text)}"
        )
    context = "\n\n".join(context_blocks)
    return (
        "You are a telecommunications standards assistant.\n"
        "Answer the question ONLY using the SOURCE excerpts below.\n"
        "Cite every factual claim inline using the exact SOURCE label in square brackets, "
        "for example [3GPP-TS-38.300 v18.0.0 | 2. NG-RAN Architecture > 2.2 Mobility Enhancements].\n"
        "If the excerpts do not contain enough evidence to answer the question, respond with EXACTLY: ABSTAIN\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\n\n"
        "ANSWER:"
    )


def generate_with_gemini(
    question: str,
    retrieved: list[RetrievedChunk],
    api_key: str,
    model: str = "gemini-2.5-flash",
    timeout_seconds: float = 20.0,
) -> tuple[str, bool]:
    """Call Gemini REST API. Returns (answer_text, model_abstained)."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    prompt = _build_grounding_prompt(question, retrieved)
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.1, "maxOutputTokens": 512},
    }
    response = httpx.post(
        url,
        params={"key": api_key},
        json=payload,
        timeout=timeout_seconds,
    )
    response.raise_for_status()
    data = response.json()
    text = (
        data.get("candidates", [{}])[0]
        .get("content", {})
        .get("parts", [{}])[0]
        .get("text", "")
        .strip()
    )
    if not text or text.upper().startswith("ABSTAIN"):
        return ABSTENTION_MESSAGE, True
    return text, False


def generate_with_cloudflare(
    question: str,
    retrieved: list[RetrievedChunk],
    account_id: str,
    api_token: str,
    model: str = "@cf/meta/llama-3.1-8b-instruct-fast",
    timeout_seconds: float = 20.0,
) -> tuple[str, bool]:
    """Call Cloudflare Workers AI chat completions API. Returns (answer_text, model_abstained)."""
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1/chat/completions"
    prompt = _build_grounding_prompt(question, retrieved)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
        "max_tokens": 512,
    }
    data = post_cloudflare_json(
        url=url,
        api_token=api_token,
        payload=payload,
        timeout_seconds=timeout_seconds,
        purpose="chat completion",
        model_env_var="CLOUDFLARE_MODEL",
    )
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise CloudflareAPIError(
            "Cloudflare Workers AI chat completion returned no choices."
        )
    message = choices[0].get("message")
    content = message.get("content") if isinstance(message, dict) else None
    text = str(content or "").strip()
    if not text or text.upper().startswith("ABSTAIN"):
        return ABSTENTION_MESSAGE, True
    return text, False


def generate_answer(
    question: str,
    retrieved: list[RetrievedChunk],
    min_rerank_score: float = 0.15,
    llm_backend: str = "auto",
    gemini_api_key: str = "",
    gemini_model: str = "gemini-2.5-flash",
    cloudflare_account_id: str = "",
    cloudflare_api_token: str = "",
    cloudflare_model: str = "@cf/meta/llama-3.1-8b-instruct-fast",
    timeout_seconds: float = 20.0,
) -> tuple[str, bool, list[Citation], str]:
    """Return (answer, abstained, citations, backend_used)."""
    if should_abstain(retrieved, min_rerank_score=min_rerank_score):
        return ABSTENTION_MESSAGE, True, [], "abstention-gate"

    citations = build_citations(retrieved)
    resolved_backend = llm_backend.lower()
    if resolved_backend == "auto":
        if cloudflare_account_id and cloudflare_api_token:
            resolved_backend = "cloudflare"
        elif gemini_api_key:
            resolved_backend = "gemini"
        else:
            resolved_backend = "extractive"

    if resolved_backend == "cloudflare":
        if not (cloudflare_account_id and cloudflare_api_token):
            answer = generate_extractive(question, retrieved)
            return answer, False, filter_used_citations(answer, citations), "extractive-fallback"
        answer, abstained = generate_with_cloudflare(
            question=question,
            retrieved=retrieved,
            account_id=cloudflare_account_id,
            api_token=cloudflare_api_token,
            model=cloudflare_model,
            timeout_seconds=timeout_seconds,
        )
        used = [] if abstained else filter_used_citations(answer, citations)
        return answer, abstained, used, f"cloudflare:{cloudflare_model}"

    if resolved_backend == "gemini":
        if not gemini_api_key:
            answer = generate_extractive(question, retrieved)
            return answer, False, filter_used_citations(answer, citations), "extractive-fallback"
        answer, abstained = generate_with_gemini(
            question=question,
            retrieved=retrieved,
            api_key=gemini_api_key,
            model=gemini_model,
            timeout_seconds=timeout_seconds,
        )
        used = [] if abstained else filter_used_citations(answer, citations)
        return answer, abstained, used, f"gemini:{gemini_model}"

    answer = generate_extractive(question, retrieved)
    return answer, False, filter_used_citations(answer, citations), "extractive"
