"""The use case: score the candidates with the cross-encoder and order them."""

import math
import time
from collections.abc import Sequence

from app.application.model_state import ModelHolder
from app.core.metrics import Telemetry
from app.domain.errors import InternalError, ModelUnavailableError
from app.domain.models import Candidate, RerankResult, ScoredCandidate


class RerankCandidates:
    def __init__(self, models: ModelHolder, telemetry: Telemetry):
        self._models = models
        self._telemetry = telemetry

    def __call__(self, query: str, candidates: Sequence[Candidate], top_n: int | None) -> RerankResult:
        encoder = self._models.current()
        if encoder is None:
            raise ModelUnavailableError()
        began = time.perf_counter()
        scores = encoder.score(query, [candidate.text for candidate in candidates])
        if len(scores) != len(candidates) or not all(math.isfinite(score) for score in scores):
            # A broken model is the service's fault, and the answer says nothing about the request.
            raise InternalError()
        # Python's sort is stable and the key adds the arrival position: equal scores keep the order they came in.
        order = sorted(range(len(candidates)), key=lambda index: (-scores[index], index))
        kept = order if top_n is None else order[:top_n]
        results = tuple(
            ScoredCandidate(candidates[index].id, scores[index], rank) for rank, index in enumerate(kept, start=1)
        )
        self._telemetry.scored(len(candidates), time.perf_counter() - began)
        return RerankResult(encoder.model_id, results)
