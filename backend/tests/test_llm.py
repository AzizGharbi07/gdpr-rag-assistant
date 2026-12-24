from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from app.core.config import Settings
from app.services.llm import (
    LlmError,
    LlmMessage,
    MockLlmClient,
    OllamaLlmClient,
    OpenAILlmClient,
    estimate_llm_cost_usd,
    get_llm_client,
)


def test_mock_llm_client_streams_grounded_answer_and_handles_empty_context() -> None:
    client = MockLlmClient()

    async def run() -> None:
        messages = [
            LlmMessage(role="system", content="Be grounded."),
            LlmMessage(
                role="user",
                content=(
                    "Sources:\n"
                    "[1] (policy.md) Belege fuer <PERSON_1> werden 10 Jahre aufbewahrt.\n"
                    "[2] (notes.md) Weitere Details.\n\n"
                    "Question: Wie lange?"
                ),
            ),
        ]
        chunks = [c async for c in client.stream_chat(messages)]
        text = "".join(c.delta for c in chunks)
        assert "[1]" in text
        assert "[2]" in text
        assert "<PERSON_1>" in text
        assert chunks[-1].done is True
        assert chunks[-1].usage is not None
        assert chunks[-1].usage.estimated_cost_usd == 0.0

        empty_text, empty_usage = await client.chat(
            [LlmMessage(role="user", content="Question: Unbekannt?")]
        )
        assert "insufficient information" in empty_text.lower()
        assert empty_usage.completion_tokens > 0

    asyncio.run(run())


def test_ollama_llm_client_streams_ndjson_and_handles_errors() -> None:
    async def run() -> None:
        ndjson = "\n".join(
            [
                json.dumps({"message": {"content": "Hallo "}, "done": False}),
                json.dumps({"message": {"content": "Welt"}, "done": False}),
                json.dumps(
                    {
                        "message": {"content": ""},
                        "done": True,
                        "prompt_eval_count": 42,
                        "eval_count": 7,
                    }
                ),
            ]
        ).encode()

        def ok_handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/api/chat"
            return httpx.Response(200, content=ndjson)

        async with httpx.AsyncClient(transport=httpx.MockTransport(ok_handler)) as http:
            client = OllamaLlmClient("http://ollama:11434", "llama3.2:3b", http_client=http)
            text, usage = await client.chat([LlmMessage(role="user", content="Hi")])

        assert text == "Hallo Welt"
        assert usage.prompt_tokens == 42
        assert usage.completion_tokens == 7
        assert usage.estimated_cost_usd == 0.0

        def err_handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, text="server error")

        async with httpx.AsyncClient(transport=httpx.MockTransport(err_handler)) as http:
            err_client = OllamaLlmClient("http://ollama:11434", "llama3.2:3b", http_client=http)
            with pytest.raises(LlmError, match="HTTP 500"):
                await err_client.chat([LlmMessage(role="user", content="Hi")])

    asyncio.run(run())


def test_openai_llm_client_streams_sse_and_computes_cost() -> None:
    async def run() -> None:
        sse = (
            b'data: {"choices":[{"delta":{"content":"Antwort "}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":"[1]"}}]}\n\n'
            b'data: {"choices":[],"usage":{"prompt_tokens":1000,"completion_tokens":500}}\n\n'
            b"data: [DONE]\n\n"
        )

        def ok_handler(request: httpx.Request) -> httpx.Response:
            assert request.headers["Authorization"] == "Bearer sk-test"
            assert request.url.path == "/v1/chat/completions"
            return httpx.Response(200, content=sse)

        async with httpx.AsyncClient(transport=httpx.MockTransport(ok_handler)) as http:
            client = OpenAILlmClient(
                base_url="https://api.openai.com/v1",
                api_key="sk-test",
                model_name="gpt-4o-mini",
                http_client=http,
            )
            text, usage = await client.chat([LlmMessage(role="user", content="Hi")])

        assert text == "Antwort [1]"
        assert usage.prompt_tokens == 1000
        assert usage.completion_tokens == 500
        assert usage.estimated_cost_usd == estimate_llm_cost_usd("openai", "gpt-4o-mini", 1000, 500)
        assert usage.estimated_cost_usd > 0.0

    asyncio.run(run())


def test_get_llm_client_routes_providers() -> None:
    assert isinstance(
        get_llm_client(Settings(_env_file=None, llm_provider="mock", embedding_provider="mock")),
        MockLlmClient,
    )
    assert isinstance(
        get_llm_client(Settings(_env_file=None, llm_provider="ollama", embedding_provider="mock")),
        OllamaLlmClient,
    )
    assert isinstance(
        get_llm_client(
            Settings(
                _env_file=None,
                privacy_mode="external_redacted",
                llm_provider="openai",
                embedding_provider="mock",
                pii_redaction_enabled=True,
                openai_api_key="sk-valid",
            )
        ),
        OpenAILlmClient,
    )
