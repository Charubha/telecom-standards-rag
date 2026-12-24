"""Shared tokenization and provider-resolution helpers."""

from __future__ import annotations

import re

TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[._-][a-zA-Z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Tokenize while preserving telecom identifiers like 38.300, rrc_inactive, fr2-2."""
    return TOKEN_RE.findall(text.lower())


def resolve_llm_backend(
    llm_backend: str,
    cloudflare_account_id: str = "",
    cloudflare_api_token: str = "",
    gemini_api_key: str = "",
) -> str:
    """Resolve the active LLM backend name or raise ValueError on invalid/unconfigured explicit choices."""
    mode = llm_backend.lower().strip()
    has_cf = bool(cloudflare_account_id and cloudflare_api_token)
    has_gemini = bool(gemini_api_key)

    if mode == "auto":
        if has_cf:
            return "cloudflare"
        if has_gemini:
            return "gemini"
        return "extractive"
    if mode == "cloudflare":
        if not has_cf:
            raise ValueError(
                "LLM_BACKEND is set to 'cloudflare', but CLOUDFLARE_ACCOUNT_ID or "
                "CLOUDFLARE_API_TOKEN is missing."
            )
        return "cloudflare"
    if mode == "gemini":
        if not has_gemini:
            raise ValueError("LLM_BACKEND is set to 'gemini', but GEMINI_API_KEY is missing.")
        return "gemini"
    if mode == "extractive":
        return "extractive"
    raise ValueError(
        f"Invalid LLM_BACKEND '{llm_backend}'. Expected one of: auto, cloudflare, gemini, extractive."
    )
