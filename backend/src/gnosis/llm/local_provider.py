"""Local OpenAI-compatible LLM adapter (e.g., Ollama / vLLM / llama.cpp server)."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator, Sequence

import httpx
from pydantic import ValidationError

from gnosis.llm.base import (
    ChatMessage,
    LLMProviderError,
    LLMStreamChunk,
    LLMUsage,
    TModel,
)
from gnosis.llm.budget import TenantBudgetGuard
from gnosis.llm.groq_provider import _strip_json_fences


class LocalOpenAICompatibleLLMProvider:
    """Swappable local LLM fallback speaking OpenAI /v1/chat/completions over HTTP."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        budget_guard: TenantBudgetGuard,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._budget_guard = budget_guard

    @property
    def provider_name(self) -> str:
        return "local"

    @property
    def model_name(self) -> str:
        return self._model

    async def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        tenant_id: uuid.UUID,
        temperature: float = 0.2,
        max_tokens: int = 512,
        timeout_seconds: float = 20.0,
    ) -> AsyncIterator[LLMStreamChunk]:
        await self._budget_guard.check_budget(tenant_id)
        started = time.perf_counter()
        body = {
            "model": self._model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }

        try:
            async with (
                asyncio.timeout(timeout_seconds),
                httpx.AsyncClient(timeout=timeout_seconds) as client,
                client.stream("POST", f"{self._base_url}/chat/completions", json=body) as resp,
            ):
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data_str = line[6:].strip()
                    if data_str == "[DONE]":
                        break
                    chunk = json.loads(data_str)
                    choices = chunk.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta", {}).get("content")
                        if delta:
                            yield LLMStreamChunk(delta=str(delta), is_final=False)

                usage = LLMUsage(
                    provider=self.provider_name,
                    model=self._model,
                    input_tokens=0,
                    output_tokens=0,
                    cost_usd=0.0,
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                )
                yield LLMStreamChunk(delta="", is_final=True, usage=usage)
        except (TimeoutError, httpx.HTTPError, ValueError) as exc:
            msg = f"Local LLM stream failed: {type(exc).__name__}"
            raise LLMProviderError(msg) from exc

    async def structured_output(
        self,
        messages: Sequence[ChatMessage],
        response_model: type[TModel],
        *,
        tenant_id: uuid.UUID,
        temperature: float = 0.1,
        max_retries: int = 2,
        timeout_seconds: float = 20.0,
    ) -> tuple[TModel, LLMUsage]:
        await self._budget_guard.check_budget(tenant_id)
        schema_json = json.dumps(response_model.model_json_schema())
        conversation = [
            {
                "role": "system",
                "content": (f"Respond ONLY with valid JSON matching this schema: {schema_json}"),
            },
            *({"role": m.role, "content": m.content} for m in messages),
        ]

        last_err: Exception | None = None
        for attempt in range(max_retries + 1):
            started = time.perf_counter()
            body = {
                "model": self._model,
                "messages": conversation,
                "temperature": temperature,
                "stream": False,
            }
            try:
                async with (
                    asyncio.timeout(timeout_seconds),
                    httpx.AsyncClient(timeout=timeout_seconds) as client,
                ):
                    resp = await client.post(f"{self._base_url}/chat/completions", json=body)
                    resp.raise_for_status()
                    data = resp.json()

                raw_text = str(data["choices"][0]["message"]["content"])
                usage_raw = data.get("usage") or {}
                usage = LLMUsage(
                    provider=self.provider_name,
                    model=self._model,
                    input_tokens=int(usage_raw.get("prompt_tokens", 0) or 0),
                    output_tokens=int(usage_raw.get("completion_tokens", 0) or 0),
                    cost_usd=0.0,
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                )
                parsed = response_model.model_validate_json(_strip_json_fences(raw_text))
                return parsed, usage
            except (ValidationError, ValueError, KeyError, IndexError) as exc:
                last_err = exc
                if attempt < max_retries:
                    conversation.append(
                        {
                            "role": "user",
                            "content": f"Validation error: {exc}. Return valid JSON only.",
                        }
                    )
                    continue
            except (TimeoutError, httpx.HTTPError) as exc:
                msg = f"Local LLM structured_output failed: {type(exc).__name__}"
                raise LLMProviderError(msg) from exc

        msg = f"Local LLM returned invalid structured output after {max_retries + 1} attempts"
        raise LLMProviderError(msg) from last_err
