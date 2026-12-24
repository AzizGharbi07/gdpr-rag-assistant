from __future__ import annotations

import json
import math

import httpx
import pytest

from app.core.config import Settings
from app.services.embeddings import (
    EmbeddingError,
    MockEmbeddingClient,
    OllamaEmbeddingClient,
    OpenAIEmbeddingClient,
    get_embedding_client,
)


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_mock_embedding_client_deterministic_normalized_and_semantic() -> None:
    client = MockEmbeddingClient(dimension=768)
    v1 = client.embed_query("Datenschutz DSGVO Aufbewahrungsfristen")
    v2 = client.embed_query("Datenschutz DSGVO Aufbewahrungsfristen")
    v_related = client.embed_query("DSGVO Aufbewahrungsfristen fuer Rechnungen")
    v_unrelated = client.embed_query("Quantum entanglement photon laser optics")

    assert len(v1) == 768
    assert v1 == v2
    assert math.isclose(math.sqrt(sum(x * x for x in v1)), 1.0, rel_tol=1e-6)
    assert _cosine(v1, v_related) > _cosine(v1, v_unrelated)


def test_ollama_embedding_client_happy_and_error_paths() -> None:
    def ok_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/embed"
        body = json.loads(request.content)
        assert body["model"] == "nomic-embed-text"
        assert body["input"] == ["alpha", "beta"]
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]})

    client = OllamaEmbeddingClient(
        base_url="http://ollama:11434",
        model="nomic-embed-text",
        dimension=3,
        http_client=httpx.Client(transport=httpx.MockTransport(ok_handler)),
    )
    vectors = client.embed_texts(["alpha", "beta"])
    assert vectors == [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]

    def bad_dim_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2]]})

    bad_client = OllamaEmbeddingClient(
        base_url="http://ollama:11434",
        model="nomic-embed-text",
        dimension=3,
        http_client=httpx.Client(transport=httpx.MockTransport(bad_dim_handler)),
    )
    with pytest.raises(EmbeddingError, match="dimension 2"):
        bad_client.embed_query("alpha")

    def server_error_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    err_client = OllamaEmbeddingClient(
        base_url="http://ollama:11434",
        model="nomic-embed-text",
        dimension=3,
        http_client=httpx.Client(transport=httpx.MockTransport(server_error_handler)),
    )
    with pytest.raises(EmbeddingError, match="failed"):
        err_client.embed_query("alpha")


def test_openai_embedding_client_sorts_by_index_and_checks_dimension() -> None:
    def ok_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer sk-test-key"
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.3, 0.4]},
                    {"index": 0, "embedding": [0.1, 0.2]},
                ]
            },
        )

    client = OpenAIEmbeddingClient(
        base_url="https://api.openai.com/v1",
        api_key="sk-test-key",
        model="text-embedding-3-small",
        dimension=2,
        http_client=httpx.Client(transport=httpx.MockTransport(ok_handler)),
    )
    assert client.embed_texts(["first", "second"]) == [[0.1, 0.2], [0.3, 0.4]]

    def bad_dim_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1]}]})

    bad_client = OpenAIEmbeddingClient(
        base_url="https://api.openai.com/v1",
        api_key="sk-test-key",
        model="text-embedding-3-small",
        dimension=2,
        http_client=httpx.Client(transport=httpx.MockTransport(bad_dim_handler)),
    )
    with pytest.raises(EmbeddingError, match="dimension 1"):
        bad_client.embed_query("first")


def test_get_embedding_client_routes_providers() -> None:
    mock_settings = Settings(_env_file=None, embedding_provider="mock", llm_provider="mock")
    assert isinstance(get_embedding_client(mock_settings), MockEmbeddingClient)

    ollama_settings = Settings(_env_file=None, embedding_provider="ollama", llm_provider="ollama")
    assert isinstance(get_embedding_client(ollama_settings), OllamaEmbeddingClient)

    openai_settings = Settings(
        _env_file=None,
        privacy_mode="external_redacted",
        embedding_provider="openai",
        llm_provider="ollama",
        pii_redaction_enabled=True,
        openai_api_key="sk-valid-key",
    )
    assert isinstance(get_embedding_client(openai_settings), OpenAIEmbeddingClient)
