"""Requests and answers of the HTTP API (contracts/rerank-api.md)."""

import re
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StrictInt, StringConstraints, create_model

from app.domain.errors import ERROR_CODES
from app.domain.models import RerankResult, UnavailableReason

# The characters that carry no text: a query made only of them would reach the model empty.
_CONTROL_OR_WHITESPACE = re.compile(r"[\x00-\x1f\x7f-\x9f\s]+")
_STRICT_INPUT = ConfigDict(extra="forbid")
MAX_ID_LENGTH = 64


def _not_blank(text: str) -> str:
    if not _CONTROL_OR_WHITESPACE.sub("", text):
        raise ValueError("must not be blank")
    return text


def _unique_ids(candidates: list) -> list:
    ids = [candidate.id for candidate in candidates]
    if len(set(ids)) != len(ids):
        # No id is quoted: it is text chosen by the caller.
        raise ValueError("candidate ids must be unique")
    return candidates


def build_request_model(max_candidates: int, max_text_length: int, max_query_length: int) -> type[BaseModel]:
    """The request with the configured limits, so that the published schema declares the ones in force."""
    text = Annotated[str, StringConstraints(strict=True, max_length=max_text_length), AfterValidator(_not_blank)]
    query = Annotated[str, StringConstraints(strict=True, max_length=max_query_length), AfterValidator(_not_blank)]
    candidate = create_model(
        "CandidateDto",
        __config__=_STRICT_INPUT,
        id=(Annotated[str, StringConstraints(strict=True, min_length=1, max_length=MAX_ID_LENGTH)], ...),
        text=(text, ...),
    )
    return create_model(
        "RerankRequest",
        __config__=ConfigDict(extra="forbid", populate_by_name=False),
        query=(query, ...),
        candidates=(
            Annotated[list[candidate], Field(min_length=1, max_length=max_candidates), AfterValidator(_unique_ids)],
            ...,
        ),
        top_n=(Annotated[StrictInt, Field(ge=1)] | None, Field(None, alias="topN")),
    )


class ScoredCandidateDto(BaseModel):
    id: str
    score: float
    rank: int


class RerankResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "model": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1@1427fd652930e4ba29e8149678df786c240d8825",
                    "results": [{"id": "0", "score": 7.42, "rank": 1}, {"id": "1", "score": -3.1, "rank": 2}],
                }
            ]
        }
    )

    model: str
    results: list[ScoredCandidateDto]

    @classmethod
    def of(cls, result: RerankResult) -> "RerankResponse":
        return cls(
            model=result.model,
            results=[ScoredCandidateDto(id=item.id, score=item.score, rank=item.rank) for item in result.results],
        )


class LiveResponse(BaseModel):
    status: Literal["UP"] = "UP"


class ReadyResponse(BaseModel):
    status: Literal["UP", "DOWN"]
    model: str | None = None
    reason: UnavailableReason | None = None


class ErrorResponse(BaseModel):
    """ApiErrorResponse of shoplab-contracts."""

    code: str = Field(json_schema_extra={"enum": list(ERROR_CODES)})
    message: str
    detail: str | None = None
