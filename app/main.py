"""ShopLab Helpdesk rerank-service: scores question-fragment pairs with a cross-encoder. It stores nothing (LAB-38)."""

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.errors import register_error_handlers, rejected
from app.api.middleware import RequestContextMiddleware
from app.api.routes import build_router
from app.application.model_state import ModelHolder
from app.application.ports import CrossEncoder
from app.application.rerank import RerankCandidates
from app.core.config import Settings, get_settings
from app.core.limits import BodyLimitMiddleware
from app.core.logging import configure_logging
from app.core.metrics import Telemetry
from app.domain.errors import PayloadTooLargeError


def transformers_factory(settings: Settings) -> Callable[[], CrossEncoder]:
    def build() -> CrossEncoder:
        # Imported here: torch takes seconds to import, and the tests and the contract export never need it.
        from app.infrastructure.transformers_encoder import TransformersCrossEncoder

        return TransformersCrossEncoder(
            settings.model_name,
            settings.model_revision,
            settings.batch_size,
            settings.max_tokens,
            settings.torch_threads,
        )

    return build


def create_app(settings: Settings | None = None, encoder_factory: Callable[[], CrossEncoder] | None = None) -> FastAPI:
    configure_logging()
    settings = settings or get_settings()
    telemetry = Telemetry()
    models = ModelHolder(encoder_factory or transformers_factory(settings), telemetry)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        # In the background: the service is alive (and answers "not ready") while the model is loading.
        models.start()
        yield

    app = FastAPI(title="ShopLab Helpdesk Rerank Service", version="1.0.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.models = models
    app.state.rerank = RerankCandidates(models, telemetry)
    app.state.telemetry = telemetry
    register_error_handlers(app)
    app.include_router(build_router(settings))
    # The last one added is the outermost: every answer, also a 413, carries the request id.
    app.add_middleware(
        BodyLimitMiddleware,
        max_bytes=settings.max_body_bytes,
        reject=lambda: rejected(PayloadTooLargeError(), telemetry),
    )
    app.add_middleware(RequestContextMiddleware, telemetry=telemetry)
    return app


app = create_app()
