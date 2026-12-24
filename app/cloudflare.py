"""Shared Cloudflare Workers AI REST helper with clear, secret-safe error handling."""

from __future__ import annotations

import httpx


class CloudflareAPIError(RuntimeError):
    """Raised when a Cloudflare Workers AI request fails."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


def _extract_error_detail(response: httpx.Response) -> tuple[str, int | None]:
    """Extract Cloudflare error message and optional code without exposing headers."""
    try:
        payload = response.json()
    except ValueError:
        return (response.text.strip()[:200] or f"HTTP {response.status_code}"), None

    errors = payload.get("errors") if isinstance(payload, dict) else None
    if isinstance(errors, list) and errors and isinstance(errors[0], dict):
        msg = str(errors[0].get("message") or f"HTTP {response.status_code}")
        code = errors[0].get("code")
        return msg, int(code) if isinstance(code, int) else None

    if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
        msg = str(payload["error"].get("message") or f"HTTP {response.status_code}")
        return msg, None

    return f"HTTP {response.status_code}", None


def post_cloudflare_json(
    url: str,
    api_token: str,
    payload: dict,
    timeout_seconds: float = 20.0,
    purpose: str = "request",
    model_env_var: str = "CLOUDFLARE_MODEL",
) -> dict:
    """POST JSON to Cloudflare Workers AI and return decoded JSON or raise CloudflareAPIError."""
    try:
        response = httpx.post(
            url,
            headers={"Authorization": f"Bearer {api_token}"},
            json=payload,
            timeout=timeout_seconds,
        )
    except httpx.TimeoutException as exc:
        raise CloudflareAPIError(
            f"Cloudflare Workers AI {purpose} timed out after {timeout_seconds}s. Try again shortly.",
            status_code=504,
        ) from exc
    except httpx.RequestError as exc:
        raise CloudflareAPIError(
            f"Could not reach Cloudflare Workers AI ({exc.__class__.__name__}). Check your internet connection.",
            status_code=502,
        ) from exc

    if response.status_code >= 400:
        detail, code = _extract_error_detail(response)
        if response.status_code in {401, 403}:
            raise CloudflareAPIError(
                "Cloudflare authentication failed (401/403). Check CLOUDFLARE_ACCOUNT_ID and "
                "CLOUDFLARE_API_TOKEN (needs Workers AI Read and Edit permissions).",
                status_code=502,
            )
        if response.status_code == 410 or code == 5028:
            raise CloudflareAPIError(
                f"Configured Cloudflare model is deprecated or unavailable: {detail}. "
                f"Update {model_env_var} in .env to an active model.",
                status_code=502,
            )
        if response.status_code == 429:
            raise CloudflareAPIError(
                "Cloudflare Workers AI rate limit or quota exceeded (429). Wait and try again.",
                status_code=502,
            )
        raise CloudflareAPIError(
            f"Cloudflare Workers AI {purpose} failed (HTTP {response.status_code}): {detail}",
            status_code=502,
        )

    try:
        data = response.json()
    except ValueError as exc:
        raise CloudflareAPIError(
            f"Cloudflare Workers AI {purpose} returned invalid JSON.",
            status_code=502,
        ) from exc

    if not isinstance(data, dict):
        raise CloudflareAPIError(
            f"Cloudflare Workers AI {purpose} returned an unexpected response format.",
            status_code=502,
        )
    if data.get("success") is False:
        errors = data.get("errors")
        msg = errors[0].get("message") if isinstance(errors, list) and errors and isinstance(errors[0], dict) else errors
        raise CloudflareAPIError(
            f"Cloudflare Workers AI {purpose} error: {msg}",
            status_code=502,
        )
    return data
