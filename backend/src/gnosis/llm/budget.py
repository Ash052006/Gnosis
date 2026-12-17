"""Per-tenant LLM token cost estimation and budget enforcement."""

from __future__ import annotations

import asyncio
import uuid

from gnosis.llm.base import LLMBudgetExceededError, LLMUsage

# Approximate per-1M-token USD pricing for budget accounting.
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "qwen/qwen3.8-27b": (0.20, 0.40),
    "openai/gpt-oss-20b": (0.10, 0.50),
    "openai/gpt-oss-120b": (0.15, 0.75),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
}
_DEFAULT_PRICING_PER_1M = (0.50, 1.50)


def estimate_cost_usd(
    *,
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> float:
    """Estimate USD spend from token counts. Local models have zero API cost."""
    if provider == "local":
        return 0.0
    in_rate, out_rate = _MODEL_PRICING_PER_1M.get(model, _DEFAULT_PRICING_PER_1M)
    return (max(0, input_tokens) * in_rate + max(0, output_tokens) * out_rate) / 1_000_000.0


class TenantBudgetGuard:
    """Tracks per-tenant cumulative LLM spend and enforces a hard USD limit."""

    def __init__(self, *, budget_usd: float) -> None:
        self._budget_usd = budget_usd
        self._spend_by_tenant: dict[uuid.UUID, float] = {}
        self._lock = asyncio.Lock()

    @property
    def budget_usd(self) -> float:
        """Configured per-tenant budget ceiling in USD."""
        return self._budget_usd

    async def check_budget(self, tenant_id: uuid.UUID) -> None:
        """Raise LLMBudgetExceededError if tenant has exhausted its budget."""
        async with self._lock:
            spent = self._spend_by_tenant.get(tenant_id, 0.0)
            if spent >= self._budget_usd:
                msg = (
                    f"Tenant {tenant_id} exceeded LLM budget "
                    f"(${spent:.4f} >= ${self._budget_usd:.4f})"
                )
                raise LLMBudgetExceededError(msg)

    async def record_usage(self, tenant_id: uuid.UUID, usage: LLMUsage) -> float:
        """Add usage cost to tenant total and return new cumulative spend."""
        async with self._lock:
            updated = self._spend_by_tenant.get(tenant_id, 0.0) + usage.cost_usd
            self._spend_by_tenant[tenant_id] = updated
            return updated

    async def get_spent(self, tenant_id: uuid.UUID) -> float:
        """Return cumulative recorded spend for a tenant."""
        async with self._lock:
            return self._spend_by_tenant.get(tenant_id, 0.0)
