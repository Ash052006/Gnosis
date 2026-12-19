"""FastAPI application factory."""

from __future__ import annotations

import contextlib
import logging
from collections.abc import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from redis.asyncio import Redis

from gnosis import __version__
from gnosis.api.routes import graph, health, interviews, ws_interview
from gnosis.core.config import Settings, get_settings
from gnosis.core.logging import configure_logging
from gnosis.interview.coverage import DialoguePolicy
from gnosis.interview.dialogue import DialogueManager
from gnosis.llm.budget import TenantBudgetGuard
from gnosis.llm.registry import create_llm_provider
from gnosis.tenancy.db import create_engine, create_session_factory
from gnosis.voice.registry import (
    VoiceProviderBundle,
    create_voice_providers,
    warmup_voice_providers,
)

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    voice_bundle: VoiceProviderBundle | None = None,
    dialogue_manager: DialogueManager | None = None,
) -> FastAPI:
    """Create and configure a Gnosis FastAPI application instance."""
    resolved_settings = settings or get_settings()
    configure_logging(
        level=resolved_settings.log_level,
        json_format=resolved_settings.log_json,
    )

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = create_engine(resolved_settings)
        session_factory = create_session_factory(engine)
        redis_client = Redis.from_url(
            resolved_settings.redis_url,
            socket_connect_timeout=resolved_settings.redis_timeout_seconds,
            socket_timeout=resolved_settings.redis_timeout_seconds,
            decode_responses=True,
        )

        budget_guard = TenantBudgetGuard(budget_usd=resolved_settings.llm_tenant_budget_usd)
        llm_provider = create_llm_provider(resolved_settings, budget_guard=budget_guard)
        resolved_voice = voice_bundle or create_voice_providers(resolved_settings)
        resolved_dialogue = dialogue_manager or DialogueManager(
            llm=llm_provider,
            llm_timeout_seconds=resolved_settings.llm_timeout_seconds,
            strategy="coverage",
            policy=DialoguePolicy(
                max_questions=resolved_settings.dialogue_max_questions,
                probing_depth=resolved_settings.dialogue_probing_depth,
                enable_paraphrase=resolved_settings.dialogue_enable_paraphrase,
            ),
        )

        if resolved_settings.voice_preload and voice_bundle is None:
            await warmup_voice_providers(resolved_voice)

        app.state.settings = resolved_settings
        app.state.engine = engine
        app.state.session_factory = session_factory
        app.state.redis_client = redis_client
        app.state.budget_guard = budget_guard
        app.state.llm_provider = llm_provider
        app.state.voice_bundle = resolved_voice
        app.state.dialogue_manager = resolved_dialogue

        logger.info("Gnosis API initialized", extra={"env": resolved_settings.env})
        try:
            yield
        finally:
            await redis_client.aclose()
            await engine.dispose()
            logger.info("Gnosis API shut down")

    app = FastAPI(
        title="Gnosis API",
        version=__version__,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    app.include_router(health.router)
    app.include_router(interviews.router)
    app.include_router(graph.router)
    app.include_router(ws_interview.router)
    return app
