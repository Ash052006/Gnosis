"""Unit tests for durable job backoff calculation and handler registry."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession

from gnosis.jobs.runner import JobRegistry, compute_backoff_seconds


def test_compute_backoff_seconds_exponential_and_capped() -> None:
    assert compute_backoff_seconds(1, base_seconds=2.0, max_seconds=30.0) == 2.0
    assert compute_backoff_seconds(2, base_seconds=2.0, max_seconds=30.0) == 4.0
    assert compute_backoff_seconds(3, base_seconds=2.0, max_seconds=30.0) == 8.0
    assert compute_backoff_seconds(4, base_seconds=2.0, max_seconds=30.0) == 16.0
    assert compute_backoff_seconds(5, base_seconds=2.0, max_seconds=30.0) == 30.0
    assert compute_backoff_seconds(8, base_seconds=2.0, max_seconds=30.0) == 30.0


async def _sample_handler(_session: AsyncSession, _payload: dict[str, object]) -> None:
    return None


def test_job_registry_registers_and_fetches() -> None:
    registry = JobRegistry()
    assert registry.get("missing") is None
    registry.register("sample.task", _sample_handler)
    assert registry.get("sample.task") is _sample_handler
