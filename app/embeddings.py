"""Dense embedding providers (Sentence-Transformers, Cloudflare Workers AI, and offline fallback)."""

from __future__ import annotations

import hashlib
import math
from typing import Protocol

from app.cloudflare import CloudflareAPIError, post_cloudflare_json
from app.text_utils import TOKEN_RE


class Embedder(Protocol):
    dimension: int

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...


class SentenceTransformerEmbedder:
    """Real neural sentence embeddings via sentence-transformers."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        get_dim = getattr(
            self.model, "get_embedding_dimension", self.model.get_sentence_embedding_dimension
        )
        self.dimension = int(get_dim())

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [vec.tolist() for vec in vectors]


class OfflineHashEmbedder:
    """Deterministic local hashing embedder for fast CI/unit tests without downloads."""

    def __init__(self, dimension: int = 384) -> None:
        self.model_name = f"offline-hash-{dimension}"
        self.dimension = dimension

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dimension
            for token in TOKEN_RE.findall(text.lower()):
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dimension
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                vec[idx] += sign
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


class CloudflareEmbedder:
    """Remote dense embeddings via Cloudflare Workers AI REST API."""

    def __init__(
        self,
        account_id: str,
        api_token: str,
        model_name: str = "@cf/baai/bge-base-en-v1.5",
        dimension: int = 768,
        timeout_seconds: float = 20.0,
        batch_size: int = 32,
    ) -> None:
        if not account_id or not api_token:
            raise ValueError(
                "CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN are required for Cloudflare embeddings."
            )
        self.account_id = account_id
        self.api_token = api_token
        self.model_name = model_name
        self.dimension = int(dimension)
        self.timeout_seconds = timeout_seconds
        self.batch_size = max(1, batch_size)
        self.url = (
            f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model_name}"
        )

    def _normalize(self, vec: list[float]) -> list[float]:
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        all_vectors: list[list[float]] = []

        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            payload = post_cloudflare_json(
                url=self.url,
                api_token=self.api_token,
                payload={"text": batch},
                timeout_seconds=self.timeout_seconds,
                purpose="embedding request",
                model_env_var="CLOUDFLARE_EMBEDDING_MODEL",
            )
            vectors = payload.get("result", {}).get("data", []) if isinstance(payload.get("result"), dict) else []
            if len(vectors) != len(batch):
                raise CloudflareAPIError(
                    f"Cloudflare embedding returned {len(vectors)} vectors for {len(batch)} texts."
                )
            for vec in vectors:
                if len(vec) != self.dimension:
                    raise ValueError(
                        f"Embedding dimension mismatch: expected {self.dimension}, got {len(vec)} "
                        f"from model {self.model_name}. Set CLOUDFLARE_EMBEDDING_DIM={len(vec)}."
                    )
                all_vectors.append(self._normalize([float(v) for v in vec]))

        return all_vectors


def build_embedder(
    use_offline: bool = False,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    offline_dim: int = 384,
    backend: str = "local",
    cloudflare_account_id: str = "",
    cloudflare_api_token: str = "",
    cloudflare_model: str = "@cf/baai/bge-base-en-v1.5",
    cloudflare_dim: int = 768,
    timeout_seconds: float = 20.0,
) -> Embedder:
    resolved = "offline" if use_offline else backend.lower().strip()
    if resolved == "offline":
        return OfflineHashEmbedder(dimension=offline_dim)
    if resolved == "cloudflare":
        return CloudflareEmbedder(
            account_id=cloudflare_account_id,
            api_token=cloudflare_api_token,
            model_name=cloudflare_model,
            dimension=cloudflare_dim,
            timeout_seconds=timeout_seconds,
        )
    if resolved == "local":
        return SentenceTransformerEmbedder(model_name=model_name)
    raise ValueError(
        f"Invalid EMBEDDING_BACKEND '{backend}'. Expected one of: local, cloudflare, offline."
    )
