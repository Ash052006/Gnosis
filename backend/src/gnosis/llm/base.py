"""Provider-agnostic LLM interfaces, usage tracking, and errors."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Sequence
from typing import Literal, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel, Field

TModel = TypeVar("TModel", bound=BaseModel)


class ChatMessage(BaseModel):
    """Single chat message passed to an LLMProvider."""

    role: Literal["system", "user", "assistant"]
    content: str


class LLMUsage(BaseModel):
    """Token, cost, and latency metadata for one LLM call."""

    provider: str
    model: str
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    latency_ms: float = Field(default=0.0, ge=0.0)


class LLMStreamChunk(BaseModel):
    """One streamed delta from an LLM response."""

    delta: str
    is_final: bool = False
    usage: LLMUsage | None = None


class LLMProviderError(RuntimeError):
    """Raised when an LLM provider fails or returns invalid output."""


class LLMBudgetExceededError(RuntimeError):
    """Raised when a tenant exceeds its configured LLM cost budget."""


@runtime_checkable
class LLMProvider(Protocol):
    """Interface for hosted (Groq, Gemini) and local LLM adapters."""

    @property
    def provider_name(self) -> str:
        """Identifier for this LLM provider."""
        ...

    @property
    def model_name(self) -> str:
        """Configured model identifier."""
        ...

    def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        tenant_id: uuid.UUID,
        temperature: float = 0.2,
        max_tokens: int = 512,
        timeout_seconds: float = 20.0,
    ) -> AsyncIterator[LLMStreamChunk]:
        """Stream assistant text deltas for a conversation."""
        ...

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
        """Generate and validate a Pydantic model with bounded retries."""
        ...
