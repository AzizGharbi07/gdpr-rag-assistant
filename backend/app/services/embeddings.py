from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from typing import Protocol

import httpx

from app.core.config import Settings

_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)


class EmbeddingError(RuntimeError):
    """Raised when generating embeddings fails or returns invalid dimensions."""


class EmbeddingClient(Protocol):
    """Interface for text embedding providers."""

    dimension: int

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def _validate_vectors(
    vectors: list[list[float]],
    expected_count: int,
    expected_dimension: int,
    provider: str,
) -> list[list[float]]:
    if len(vectors) != expected_count:
        raise EmbeddingError(
            f"{provider} returned {len(vectors)} embeddings, expected {expected_count}."
        )
    for idx, vec in enumerate(vectors):
        if len(vec) != expected_dimension:
            raise EmbeddingError(
                f"{provider} embedding[{idx}] has dimension {len(vec)}, "
                f"expected {expected_dimension}."
            )
    return vectors


class MockEmbeddingClient:
    """Deterministic feature-hashing embeddings for CI and local testing without external APIs."""

    def __init__(self, dimension: int = 768) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive.")
        self.dimension = dimension

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        tokens = _TOKEN_RE.findall(text.lower())
        features: list[str] = list(tokens)
        for token in tokens:
            if len(token) >= 3:
                for i in range(len(token) - 2):
                    features.append(f"ng:{token[i : i + 3]}")

        for feature in features:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            raw = int.from_bytes(digest, "big")
            bucket = raw % self.dimension
            sign = 1.0 if ((raw >> 63) & 1) == 0 else -1.0
            vec[bucket] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        return [self._embed_one(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class OllamaEmbeddingClient:
    """Client for local Ollama `/api/embed` endpoint."""

    def __init__(
        self,
        base_url: str,
        model: str,
        dimension: int,
        timeout: float = 30.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.dimension = dimension
        self.timeout = timeout
        self._http_client = http_client

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []

        url = f"{self.base_url}/api/embed"
        payload = {"model": self.model, "input": list(texts)}
        try:
            if self._http_client is not None:
                response = self._http_client.post(url, json=payload, timeout=self.timeout)
            else:
                with httpx.Client(timeout=self.timeout) as client:
                    response = client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise EmbeddingError(f"Ollama embedding request failed: {exc}") from exc

        raw_embeddings = data.get("embeddings")
        if not isinstance(raw_embeddings, list):
            raise EmbeddingError("Ollama response missing 'embeddings' list.")

        vectors = [[float(x) for x in vec] for vec in raw_embeddings]
        return _validate_vectors(vectors, len(texts), self.dimension, "Ollama")

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]


class OpenAIEmbeddingClient:
    """Client for OpenAI-compatible `/embeddings` endpoint."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        dimension: int,
        timeout: float = 30.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.dimension = dimension
        self.timeout = timeout
        self._http_client = http_client

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []

        url = f"{self.base_url}/embeddings"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        payload = {"model": self.model, "input": list(texts), "dimensions": self.dimension}
        try:
            if self._http_client is not None:
                response = self._http_client.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )
            else:
                with httpx.Client(timeout=self.timeout) as client:
                    response = client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise EmbeddingError(f"OpenAI embedding request failed: {exc}") from exc

        items = data.get("data")
        if not isinstance(items, list):
            raise EmbeddingError("OpenAI embedding response missing 'data' list.")

        sorted_items = sorted(items, key=lambda item: item.get("index", 0))
        vectors = [[float(x) for x in item.get("embedding", [])] for item in sorted_items]
        return _validate_vectors(vectors, len(texts), self.dimension, "OpenAI")

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]


def get_embedding_client(settings: Settings) -> EmbeddingClient:
    """Instantiate the configured embedding client based on application settings."""
    if settings.embedding_provider == "mock":
        return MockEmbeddingClient(dimension=settings.embedding_dimension)

    if settings.embedding_provider == "ollama":
        return OllamaEmbeddingClient(
            base_url=settings.ollama_base_url,
            model=settings.ollama_embed_model,
            dimension=settings.embedding_dimension,
        )

    if settings.embedding_provider == "openai":
        api_key = settings.openai_api_key.get_secret_value() if settings.openai_api_key else ""
        if not api_key.strip():
            raise EmbeddingError("OPENAI_API_KEY is required for OpenAI embeddings.")
        return OpenAIEmbeddingClient(
            base_url=settings.openai_base_url,
            api_key=api_key,
            model=settings.openai_embed_model,
            dimension=settings.embedding_dimension,
        )

    raise EmbeddingError(f"Unsupported embedding provider: {settings.embedding_provider!r}")
