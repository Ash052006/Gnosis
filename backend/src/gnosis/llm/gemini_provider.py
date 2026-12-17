"""Gemini LLM provider adapter using the google-genai SDK."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator, Sequence

from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import ValidationError

from gnosis.llm.base import (
    ChatMessage,
    LLMProviderError,
    LLMStreamChunk,
    LLMUsage,
    TModel,
)
from gnosis.llm.budget import TenantBudgetGuard, estimate_cost_usd
from gnosis.llm.groq_provider import _strip_json_fences


def _split_system_and_contents(
    messages: Sequence[ChatMessage],
) -> tuple[str | None, list[types.Content]]:
    system_parts: list[str] = []
    contents: list[types.Content] = []
    for msg in messages:
        if msg.role == "system":
            system_parts.append(msg.content)
        else:
            role = "model" if msg.role == "assistant" else "user"
            contents.append(
                types.Content(role=role, parts=[types.Part.from_text(text=msg.content)])
            )
    system_instruction = "\n\n".join(system_parts) if system_parts else None
    if not contents:
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text="Begin.")]))
    return system_instruction, contents


class GeminiLLMProvider:
    """Async Google Gemini adapter implementing LLMProvider."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        budget_guard: TenantBudgetGuard,
    ) -> None:
        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._budget_guard = budget_guard

    @property
    def provider_name(self) -> str:
        return "gemini"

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
        system_instruction, contents = _split_system_and_contents(messages)
        config = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
            system_instruction=system_instruction,
        )

        try:
            async with asyncio.timeout(timeout_seconds):
                stream = await self._client.aio.models.generate_content_stream(
                    model=self._model,
                    contents=contents,
                    config=config,
                )
                in_tok = 0
                out_tok = 0
                async for chunk in stream:
                    text = getattr(chunk, "text", None)
                    if text:
                        yield LLMStreamChunk(delta=text, is_final=False)
                    meta = getattr(chunk, "usage_metadata", None)
                    if meta is not None:
                        in_tok = int(getattr(meta, "prompt_token_count", 0) or 0)
                        out_tok = int(getattr(meta, "candidates_token_count", 0) or 0)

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
                yield LLMStreamChunk(delta="", is_final=True, usage=usage)
        except (TimeoutError, APIError, OSError) as exc:
            msg = f"Gemini stream failed: {type(exc).__name__}"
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
        system_instruction, contents = _split_system_and_contents(messages)
        schema_prompt = (
            "Return ONLY valid JSON conforming to this schema: "
            f"{json.dumps(response_model.model_json_schema())}"
        )
        full_system = (
            f"{system_instruction}\n\n{schema_prompt}" if system_instruction else schema_prompt
        )

        last_err: Exception | None = None
        for attempt in range(max_retries + 1):
            await self._budget_guard.check_budget(tenant_id)
            started = time.perf_counter()
            config = types.GenerateContentConfig(
                temperature=temperature,
                system_instruction=full_system,
                response_mime_type="application/json",
            )
            try:
                async with asyncio.timeout(timeout_seconds):
                    resp = await self._client.aio.models.generate_content(
                        model=self._model,
                        contents=contents,
                        config=config,
                    )
                raw_text = getattr(resp, "text", "") or ""
                meta = getattr(resp, "usage_metadata", None)
                in_tok = int(getattr(meta, "prompt_token_count", 0) or 0) if meta else 0
                out_tok = int(getattr(meta, "candidates_token_count", 0) or 0) if meta else 0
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
                    contents.append(
                        types.Content(
                            role="user",
                            parts=[
                                types.Part.from_text(
                                    text=f"Validation failed: {exc}. Return valid JSON only."
                                )
                            ],
                        )
                    )
                    continue
            except (TimeoutError, APIError, OSError) as exc:
                msg = f"Gemini structured_output failed: {type(exc).__name__}"
                raise LLMProviderError(msg) from exc

        msg = f"Gemini returned invalid structured output after {max_retries + 1} attempts"
        raise LLMProviderError(msg) from last_err
