"""Citation-grounded answer generation with abstention (Cloudflare, Gemini, + extractive fallback)."""

from __future__ import annotations

import re

import httpx

from app.cloudflare import CloudflareAPIError, post_cloudflare_json
from app.schemas import Citation, RetrievedChunk
from app.text_utils import resolve_llm_backend, tokenize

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


SOURCE_ID_BRACKET_RE = re.compile(r"\[((?:S\d+)(?:\s*,\s*S\d+)*)\]")
SOURCE_ID_RE = re.compile(r"S\d+")


def filter_used_citations(answer: str, citations: list[Citation]) -> list[Citation]:
    """Return only citations whose exact label appears in the answer text (deduplicated)."""
    seen: set[str] = set()
    used: list[Citation] = []
    for cit in citations:
        if cit.label in answer and cit.label not in seen:
            seen.add(cit.label)
            used.append(cit)
    return used


def resolve_and_verify_citations(
    answer: str,
    retrieved: list[RetrievedChunk],
    citations: list[Citation],
) -> tuple[str, bool, list[Citation]]:
    """Map [S1]-style source IDs to canonical labels and reject hallucinated IDs."""
    id_map = {f"S{idx}": (item, cit) for idx, (item, cit) in enumerate(zip(retrieved, citations), start=1)}
    matches = list(SOURCE_ID_BRACKET_RE.finditer(answer))
    if not matches:
        # Backward-compatible path if a model/mock emits canonical [doc vX | section] labels.
        return answer, False, filter_used_citations(answer, citations)

    valid_ids_ordered: list[str] = []
    invalid_ids: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        ids = SOURCE_ID_RE.findall(match.group(1))
        replacements: list[str] = []
        for sid in ids:
            if sid in id_map:
                if sid not in valid_ids_ordered:
                    valid_ids_ordered.append(sid)
                replacements.append(id_map[sid][1].label)
            else:
                invalid_ids.append(sid)
        return " ".join(replacements)

    resolved_answer = SOURCE_ID_BRACKET_RE.sub(_replace, answer)
    if invalid_ids and not valid_ids_ordered:
        return ABSTENTION_MESSAGE, True, []
    if invalid_ids:
        # Drop hallucinated tags cleanly and abstain if no grounded label remains.
        resolved_answer = re.sub(r"\s{2,}", " ", resolved_answer).strip()
    verified = [id_map[sid][1] for sid in valid_ids_ordered]
    return resolved_answer, False, verified


def _generate_extractive_with_indices(
    question: str, retrieved: list[RetrievedChunk]
) -> tuple[str, list[int]]:
    """Deterministic, zero-cost grounded answer returning (answer, used_chunk_indices)."""
    q_tokens = set(tokenize(question))
    scored_sentences: list[tuple[float, str, str, int]] = []

    for rank, item in enumerate(retrieved):
        body = _chunk_body(item.chunk.text)
        label = item.chunk.citation_label
        for sentence in SENTENCE_SPLIT_RE.split(body.replace("\n", " ")):
            s_clean = sentence.strip()
            if len(s_clean) < 20:
                continue
            s_tokens = set(tokenize(s_clean))
            overlap = len(q_tokens & s_tokens) / max(len(q_tokens), 1)
            score = (0.65 * overlap) + (0.35 * item.rerank_score) - (0.02 * rank)
            scored_sentences.append((score, s_clean, label, rank))

    if not scored_sentences:
        top = retrieved[0]
        return f"{_chunk_body(top.chunk.text)} {top.chunk.citation_label}", [0]

    scored_sentences.sort(key=lambda t: t[0], reverse=True)
    selected: list[str] = []
    used_sentences: set[str] = set()
    used_indices: list[int] = []

    for _, sentence, label, rank in scored_sentences:
        if sentence in used_sentences:
            continue
        used_sentences.add(sentence)
        selected.append(f"{sentence} {label}")
        if rank not in used_indices:
            used_indices.append(rank)
        if len(selected) >= 3:
            break

    return " ".join(selected), used_indices


def generate_extractive(question: str, retrieved: list[RetrievedChunk]) -> str:
    """Deterministic, zero-cost grounded answer selecting the best matching sentences."""
    answer, _ = _generate_extractive_with_indices(question, retrieved)
    return answer


def _build_grounding_prompt(question: str, retrieved: list[RetrievedChunk]) -> str:
    context_blocks = []
    for idx, item in enumerate(retrieved, start=1):
        context_blocks.append(
            f"[S{idx}] {item.chunk.citation_label}:\n{_chunk_body(item.chunk.text)}"
        )
    context = "\n\n".join(context_blocks)
    return (
        "You are a telecommunications standards assistant.\n"
        "Answer the question ONLY using the numbered source excerpts below.\n"
        "Cite every factual claim inline using ONLY the short source ID in square brackets, "
        "for example [S1] or [S2]. Never invent source IDs.\n"
        "If the excerpts do not contain enough evidence to answer the question, respond with EXACTLY: ABSTAIN\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\n\n"
        "ANSWER:"
    )


def _is_llm_abstention(text: str) -> bool:
    """Detect empty output or an ABSTAIN marker at the start or standalone final line."""
    cleaned = text.strip()
    if not cleaned:
        return True
    if cleaned.upper().startswith("ABSTAIN"):
        return True
    last_line = cleaned.splitlines()[-1].strip().strip(".*_`").upper()
    return last_line == "ABSTAIN"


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
    try:
        response = httpx.post(
            url,
            headers={"x-goog-api-key": api_key},
            json=payload,
            timeout=timeout_seconds,
        )
    except httpx.TimeoutException as exc:
        raise RuntimeError(f"Gemini API request timed out after {timeout_seconds}s.") from exc
    except httpx.RequestError as exc:
        raise RuntimeError(f"Could not reach Gemini API ({exc.__class__.__name__}).") from exc

    if response.status_code >= 400:
        raise RuntimeError(f"Gemini API request failed (HTTP {response.status_code}).")

    try:
        data = response.json()
    except ValueError as exc:
        raise RuntimeError("Gemini API returned invalid JSON.") from exc

    text = (
        data.get("candidates", [{}])[0]
        .get("content", {})
        .get("parts", [{}])[0]
        .get("text", "")
        .strip()
    )
    if _is_llm_abstention(text):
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
    if _is_llm_abstention(text):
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
    resolved_backend = resolve_llm_backend(
        llm_backend=llm_backend,
        cloudflare_account_id=cloudflare_account_id,
        cloudflare_api_token=cloudflare_api_token,
        gemini_api_key=gemini_api_key,
    )

    if resolved_backend == "cloudflare":
        answer, abstained = generate_with_cloudflare(
            question=question,
            retrieved=retrieved,
            account_id=cloudflare_account_id,
            api_token=cloudflare_api_token,
            model=cloudflare_model,
            timeout_seconds=timeout_seconds,
        )
        if abstained:
            return answer, True, [], f"cloudflare:{cloudflare_model}"
        verified_ans, verify_abstained, used = resolve_and_verify_citations(
            answer, retrieved, citations
        )
        backend = "abstention-ungrounded" if verify_abstained else f"cloudflare:{cloudflare_model}"
        return verified_ans, verify_abstained, used, backend

    if resolved_backend == "gemini":
        answer, abstained = generate_with_gemini(
            question=question,
            retrieved=retrieved,
            api_key=gemini_api_key,
            model=gemini_model,
            timeout_seconds=timeout_seconds,
        )
        if abstained:
            return answer, True, [], f"gemini:{gemini_model}"
        verified_ans, verify_abstained, used = resolve_and_verify_citations(
            answer, retrieved, citations
        )
        backend = "abstention-ungrounded" if verify_abstained else f"gemini:{gemini_model}"
        return verified_ans, verify_abstained, used, backend

    answer, used_indices = _generate_extractive_with_indices(question, retrieved)
    used_citations = [citations[idx] for idx in used_indices]
    return answer, False, used_citations, "extractive"
