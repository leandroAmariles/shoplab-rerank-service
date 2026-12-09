"""HTTP routes. No logic here: they build the command and call the use case."""

from fastapi import APIRouter, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST

from app.api.schemas import ErrorResponse, LiveResponse, ReadyResponse, RerankResponse, build_request_model
from app.core.config import Settings
from app.domain.models import Candidate


def errors(*statuses: int) -> dict:
    return {status: {"model": ErrorResponse} for status in statuses}


def build_router(settings: Settings) -> APIRouter:
    router = APIRouter()
    rerank_request = build_request_model(settings.max_candidates, settings.max_text_length, settings.max_query_length)

    # A plain `def` on purpose: scoring takes hundreds of milliseconds of CPU, so FastAPI runs it in its thread pool
    # and the event loop keeps answering health checks. torch releases the GIL while it computes (research R3).
    @router.post("/rerank", response_model=RerankResponse, responses=errors(413, 422, 500, 503))
    def rerank(body: rerank_request, request: Request) -> RerankResponse:
        candidates = [Candidate(item.id, item.text) for item in body.candidates]
        return RerankResponse.of(request.app.state.rerank(body.query, candidates, body.top_n))

    @router.get("/health/live", response_model=LiveResponse)
    def live() -> LiveResponse:
        return LiveResponse()

    @router.get(
        "/health/ready",
        response_model=ReadyResponse,
        response_model_exclude_none=True,
        responses={503: {"model": ReadyResponse}},
    )
    def ready(request: Request, response: Response) -> ReadyResponse:
        models = request.app.state.models
        encoder = models.current()
        if encoder is None:
            response.status_code = 503
            return ReadyResponse(status="DOWN", reason=models.reason)
        return ReadyResponse(status="UP", model=encoder.model_id)

    @router.get("/metrics", include_in_schema=False)
    def metrics(request: Request) -> Response:
        return Response(request.app.state.telemetry.render(), media_type=CONTENT_TYPE_LATEST)

    return router
