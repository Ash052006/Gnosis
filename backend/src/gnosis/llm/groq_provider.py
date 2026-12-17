"""Groq LLM provider adapter."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator, Sequence
from typing import Any, cast

from groq import AsyncGroq, GroqError
from pydantic import ValidationError

from gnosis.llm.base import (
    ChatMessage,
    LLMProviderError,
    LLMStreamChunk,
    LLMUsage,
    TModel,
)
from gnosis.llm.budget import TenantBudgetGuard, estimate_cost_usd


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            return "\n".join(lines[1:-1]).strip()
    return text


class GroqLLMProvider:
    """Async Groq adapter implementing LLMProvider."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        budget_guard: TenantBudgetGuard,
    ) -> None:
        self._client = AsyncGroq(api_key=api_key)
        self._model = model
        self._budget_guard = budget_guard

    @property
    def provider_name(self) -> str:
        return "groq"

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
        payload_messages: list[dict[str, str]] = [
            {"role": m.role, "content": m.content} for m in messages
        ]

        try:
            async with asyncio.timeout(timeout_seconds):
                stream = await self._client.chat.completions.create(
                    model=self._model,
                    messages=cast(Any, payload_messages),
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=True,
                )
                input_tokens = 0
                output_tokens = 0
                async for chunk in stream:
                    delta = chunk.choices[0].delta.content if chunk.choices else None
                    if delta:
                        yield LLMStreamChunk(delta=delta, is_final=False)
                    usage_obj = getattr(chunk, "x_groq", None)
                    if usage_obj is not None and getattr(usage_obj, "usage", None) is not None:
                        input_tokens = int(usage_obj.usage.prompt_tokens or 0)
                        output_tokens = int(usage_obj.usage.completion_tokens or 0)

                latency_ms = (time.perf_counter() - started) * 1000.0
                usage = LLMUsage(
                    provider=self.provider_name,
                    model=self._model,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cost_usd=estimate_cost_usd(
                        provider=self.provider_name,
                        model=self._model,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                    ),
                    latency_ms=latency_ms,
                )
                await self._budget_guard.record_usage(tenant_id, usage)
                yield LLMStreamChunk(delta="", is_final=True, usage=usage)
        except (TimeoutError, GroqError, OSError) as exc:
            msg = f"Groq stream failed: {type(exc).__name__}"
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
        system_guard = ChatMessage(
            role="system",
            content=(
                "Return ONLY valid JSON matching this JSON schema, with no markdown "
                f"or extra commentary: {schema_json}"
            ),
        )
        conversation: list[dict[str, str]] = [
            {"role": system_guard.role, "content": system_guard.content},
            *({"role": m.role, "content": m.content} for m in messages),
        ]

        last_err: Exception | None = None
        for attempt in range(max_retries + 1):
            await self._budget_guard.check_budget(tenant_id)
            started = time.perf_counter()
            try:
                async with asyncio.timeout(timeout_seconds):
                    resp = await self._client.chat.completions.create(
                        model=self._model,
                        messages=cast(Any, conversation),
                        temperature=temperature,
                        response_format={"type": "json_object"},
                    )
                raw_text = resp.choices[0].message.content or ""
                usage_raw = resp.usage
                in_tok = int(usage_raw.prompt_tokens) if usage_raw else 0
                out_tok = int(usage_raw.completion_tokens) if usage_raw else 0
                usage = LLMUsage(
                    provider=self.provider_name,
                    model=self._model,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cost_usd=estimate_cost_usd(
                        provider=self.provider_name,
                        model=self._model,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                    ),
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                )
                await self._budget_guard.record_usage(tenant_id, usage)
                parsed = response_model.model_validate_json(_strip_json_fences(raw_text))
                return parsed, usage
            except (ValidationError, ValueError) as exc:
                last_err = exc
                if attempt < max_retries:
                    conversation.append(
                        {
                            "role": "user",
                            "content": f"Validation error: {exc}. Return corrected JSON only.",
                        }
                    )
                    continue
            except (TimeoutError, GroqError, OSError) as exc:
                msg = f"Groq structured_output failed: {type(exc).__name__}: {exc}"
                raise LLMProviderError(msg) from exc

        msg = f"Groq returned invalid structured output after {max_retries + 1} attempts"
        raise LLMProviderError(msg) from last_err
