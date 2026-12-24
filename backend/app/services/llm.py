from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

import httpx

from app.core.config import Settings

MessageRole = Literal["system", "user", "assistant"]

_SOURCE_LINE_RE = re.compile(r"^\[(\d+)\]\s*(.+)$", flags=re.MULTILINE)

# USD per 1M tokens: (input_rate, output_rate)
_OPENAI_PRICING: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}
_DEFAULT_OPENAI_PRICING = (0.50, 1.50)


class LlmError(RuntimeError):
    """Raised when an LLM chat or streaming request fails."""


@dataclass(frozen=True)
class LlmMessage:
    """Single chat message passed to an LLM provider."""

    role: MessageRole
    content: str


@dataclass(frozen=True)
class LlmUsage:
    """Token usage and estimated cost for an LLM call."""

    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float


@dataclass(frozen=True)
class LlmChunk:
    """Incremental chunk yielded during streaming chat generation."""

    delta: str
    done: bool = False
    usage: LlmUsage | None = None


class LlmClient(Protocol):
    """Async interface for chat and streaming LLM providers."""

    provider: str
    model_name: str

    def stream_chat(
        self,
        messages: Sequence[LlmMessage],
        *,
        temperature: float = 0.1,
    ) -> AsyncIterator[LlmChunk]: ...

    async def chat(
        self,
        messages: Sequence[LlmMessage],
        *,
        temperature: float = 0.1,
    ) -> tuple[str, LlmUsage]: ...


def _estimate_tokens(text: str) -> int:
    words = text.split()
    return max(1, len(words)) if words else 0


def estimate_llm_cost_usd(
    provider: str,
    model_name: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    """Estimate call cost in USD (always 0.0 for local Ollama and mock providers)."""
    if provider in {"ollama", "mock"}:
        return 0.0

    input_rate, output_rate = _OPENAI_PRICING.get(model_name, _DEFAULT_OPENAI_PRICING)
    cost = (prompt_tokens * input_rate + completion_tokens * output_rate) / 1_000_000
    return round(cost, 6)


class MockLlmClient:
    """Deterministic grounded LLM client for CI and offline local testing."""

    def __init__(self, model_name: str = "mock-gdpr-llm") -> None:
        self.provider = "mock"
        self.model_name = model_name

    def _compose_answer(self, messages: Sequence[LlmMessage]) -> str:
        user_content = next(
            (msg.content for msg in reversed(messages) if msg.role == "user"),
            "",
        )
        sources = _SOURCE_LINE_RE.findall(user_content)
        if not sources:
            return (
                "Based on the provided documents, there is insufficient information "
                "to answer this question."
            )

        lead_idx, lead_text = sources[0]
        lead_excerpt = lead_text.strip()[:220]
        parts = [f"Based on the retrieved policy documents, {lead_excerpt} [{lead_idx}]"]
        if len(sources) > 1:
            second_idx, _ = sources[1]
            parts.append(f"Additional supporting context is available in [{second_idx}].")
        return " ".join(parts)

    async def stream_chat(
        self,
        messages: Sequence[LlmMessage],
        *,
        temperature: float = 0.1,
    ) -> AsyncIterator[LlmChunk]:
        _ = temperature
        prompt_tokens = sum(_estimate_tokens(msg.content) for msg in messages)
        answer = self._compose_answer(messages)
        words = answer.split(" ")
        for idx, word in enumerate(words):
            suffix = " " if idx < len(words) - 1 else ""
            yield LlmChunk(delta=f"{word}{suffix}")

        completion_tokens = _estimate_tokens(answer)
        yield LlmChunk(
            delta="",
            done=True,
            usage=LlmUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                estimated_cost_usd=0.0,
            ),
        )

    async def chat(
        self,
        messages: Sequence[LlmMessage],
        *,
        temperature: float = 0.1,
    ) -> tuple[str, LlmUsage]:
        chunks: list[str] = []
        usage = LlmUsage(prompt_tokens=0, completion_tokens=0, estimated_cost_usd=0.0)
        async for chunk in self.stream_chat(messages, temperature=temperature):
            if chunk.delta:
                chunks.append(chunk.delta)
            if chunk.usage is not None:
                usage = chunk.usage
        return "".join(chunks), usage


class OllamaLlmClient:
    """Async streaming client for Ollama `/api/chat` (NDJSON protocol)."""

    def __init__(
        self,
        base_url: str,
        model_name: str,
        timeout: float = 60.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.provider = "ollama"
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.timeout = timeout
        self._http_client = http_client

    async def _iter_stream(
        self,
        client: httpx.AsyncClient,
        messages: Sequence[LlmMessage],
        temperature: float,
    ) -> AsyncIterator[LlmChunk]:
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model_name,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": True,
            "options": {"temperature": temperature},
        }
        prompt_tokens = sum(_estimate_tokens(m.content) for m in messages)
        emitted_parts: list[str] = []
        done_seen = False

        try:
            async with client.stream("POST", url, json=payload, timeout=self.timeout) as response:
                if response.status_code >= 400:
                    detail = (await response.aread()).decode("utf-8", errors="replace")
                    raise LlmError(f"Ollama HTTP {response.status_code}: {detail}")

                async for line in response.aiter_lines():
                    stripped = line.strip()
                    if not stripped:
                        continue
                    data = json.loads(stripped)
                    message = data.get("message") or {}
                    delta = str(message.get("content") or "")
                    if delta:
                        emitted_parts.append(delta)
                        yield LlmChunk(delta=delta)

                    if data.get("done") is True:
                        done_seen = True
                        p_tokens = int(data.get("prompt_eval_count") or prompt_tokens)
                        c_tokens = int(
                            data.get("eval_count") or _estimate_tokens("".join(emitted_parts))
                        )
                        yield LlmChunk(
                            delta="",
                            done=True,
                            usage=LlmUsage(
                                prompt_tokens=p_tokens,
                                completion_tokens=c_tokens,
                                estimated_cost_usd=0.0,
                            ),
                        )
        except (httpx.HTTPError, ValueError) as exc:
            raise LlmError(f"Ollama chat stream failed: {exc}") from exc

        if not done_seen:
            yield LlmChunk(
                delta="",
                done=True,
                usage=LlmUsage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=_estimate_tokens("".join(emitted_parts)),
                    estimated_cost_usd=0.0,
                ),
            )

    async def stream_chat(
        self,
        messages: Sequence[LlmMessage],
        *,
        temperature: float = 0.1,
    ) -> AsyncIterator[LlmChunk]:
        if self._http_client is not None:
            async for chunk in self._iter_stream(self._http_client, messages, temperature):
                yield chunk
        else:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                async for chunk in self._iter_stream(client, messages, temperature):
                    yield chunk

    async def chat(
        self,
        messages: Sequence[LlmMessage],
        *,
        temperature: float = 0.1,
    ) -> tuple[str, LlmUsage]:
        parts: list[str] = []
        usage = LlmUsage(prompt_tokens=0, completion_tokens=0, estimated_cost_usd=0.0)
        async for chunk in self.stream_chat(messages, temperature=temperature):
            if chunk.delta:
                parts.append(chunk.delta)
            if chunk.usage is not None:
                usage = chunk.usage
        return "".join(parts), usage


class OpenAILlmClient:
    """Async streaming client for OpenAI-compatible `/chat/completions` (SSE protocol)."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model_name: str,
        timeout: float = 60.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.provider = "openai"
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model_name = model_name
        self.timeout = timeout
        self._http_client = http_client

    async def _iter_stream(
        self,
        client: httpx.AsyncClient,
        messages: Sequence[LlmMessage],
        temperature: float,
    ) -> AsyncIterator[LlmChunk]:
        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        payload = {
            "model": self.model_name,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": temperature,
        }
        prompt_tokens_est = sum(_estimate_tokens(m.content) for m in messages)
        emitted_parts: list[str] = []
        observed_usage: tuple[int, int] | None = None

        try:
            async with client.stream(
                "POST",
                url,
                headers=headers,
                json=payload,
                timeout=self.timeout,
            ) as response:
                if response.status_code >= 400:
                    detail = (await response.aread()).decode("utf-8", errors="replace")
                    raise LlmError(f"OpenAI HTTP {response.status_code}: {detail}")

                async for line in response.aiter_lines():
                    stripped = line.strip()
                    if not stripped or not stripped.startswith("data:"):
                        continue
                    data_str = stripped[5:].strip()
                    if data_str == "[DONE]":
                        break
                    data = json.loads(data_str)

                    usage_obj = data.get("usage")
                    if isinstance(usage_obj, dict):
                        observed_usage = (
                            int(usage_obj.get("prompt_tokens") or 0),
                            int(usage_obj.get("completion_tokens") or 0),
                        )

                    choices = data.get("choices") or []
                    if choices:
                        delta = str((choices[0].get("delta") or {}).get("content") or "")
                        if delta:
                            emitted_parts.append(delta)
                            yield LlmChunk(delta=delta)
        except (httpx.HTTPError, ValueError) as exc:
            raise LlmError(f"OpenAI chat stream failed: {exc}") from exc

        if observed_usage is not None:
            p_tokens, c_tokens = observed_usage
        else:
            p_tokens = prompt_tokens_est
            c_tokens = _estimate_tokens("".join(emitted_parts))

        yield LlmChunk(
            delta="",
            done=True,
            usage=LlmUsage(
                prompt_tokens=p_tokens,
                completion_tokens=c_tokens,
                estimated_cost_usd=estimate_llm_cost_usd(
                    self.provider,
                    self.model_name,
                    p_tokens,
                    c_tokens,
                ),
            ),
        )

    async def stream_chat(
        self,
        messages: Sequence[LlmMessage],
        *,
        temperature: float = 0.1,
    ) -> AsyncIterator[LlmChunk]:
        if self._http_client is not None:
            async for chunk in self._iter_stream(self._http_client, messages, temperature):
                yield chunk
        else:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                async for chunk in self._iter_stream(client, messages, temperature):
                    yield chunk

    async def chat(
        self,
        messages: Sequence[LlmMessage],
        *,
        temperature: float = 0.1,
    ) -> tuple[str, LlmUsage]:
        parts: list[str] = []
        usage = LlmUsage(prompt_tokens=0, completion_tokens=0, estimated_cost_usd=0.0)
        async for chunk in self.stream_chat(messages, temperature=temperature):
            if chunk.delta:
                parts.append(chunk.delta)
            if chunk.usage is not None:
                usage = chunk.usage
        return "".join(parts), usage


def get_llm_client(settings: Settings) -> LlmClient:
    """Instantiate the configured async LLM client from application settings."""
    if settings.llm_provider == "mock":
        return MockLlmClient()

    if settings.llm_provider == "ollama":
        return OllamaLlmClient(
            base_url=settings.ollama_base_url,
            model_name=settings.ollama_chat_model,
        )

    if settings.llm_provider == "openai":
        api_key = settings.openai_api_key.get_secret_value() if settings.openai_api_key else ""
        if not api_key.strip():
            raise LlmError("OPENAI_API_KEY is required for OpenAI chat completions.")
        return OpenAILlmClient(
            base_url=settings.openai_base_url,
            api_key=api_key,
            model_name=settings.openai_chat_model,
        )

    raise LlmError(f"Unsupported LLM provider: {settings.llm_provider!r}")
