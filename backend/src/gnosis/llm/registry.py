"""Config-driven LLM provider registry."""

from __future__ import annotations

from gnosis.core.config import Settings
from gnosis.llm.base import LLMProvider
from gnosis.llm.budget import TenantBudgetGuard
from gnosis.llm.gemini_provider import GeminiLLMProvider
from gnosis.llm.groq_provider import GroqLLMProvider
from gnosis.llm.local_provider import LocalOpenAICompatibleLLMProvider


def create_llm_provider(
    settings: Settings,
    *,
    budget_guard: TenantBudgetGuard | None = None,
) -> LLMProvider | None:
    """Instantiate the configured LLMProvider, or return None if key is unconfigured."""
    guard = budget_guard or TenantBudgetGuard(budget_usd=settings.llm_tenant_budget_usd)

    if settings.llm_primary_provider == "groq":
        if settings.groq_api_key is None:
            return None
        return GroqLLMProvider(
            api_key=settings.groq_api_key.get_secret_value(),
            model=settings.llm_model_groq,
            budget_guard=guard,
        )

    if settings.llm_primary_provider == "gemini":
        if settings.gemini_api_key is None:
            return None
        return GeminiLLMProvider(
            api_key=settings.gemini_api_key.get_secret_value(),
            model=settings.llm_model_gemini,
            budget_guard=guard,
        )

    return LocalOpenAICompatibleLLMProvider(
        base_url=settings.llm_local_base_url,
        model=settings.llm_model_local,
        budget_guard=guard,
    )
