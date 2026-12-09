"""Domain types of the reranking service (specs/LAB-38, data-model.md)."""

from dataclasses import dataclass
from enum import StrEnum


class UnavailableReason(StrEnum):
    """Why there is no model to score with."""

    LOADING = "LOADING"
    LOAD_FAILED = "LOAD_FAILED"


@dataclass(frozen=True)
class Candidate:
    id: str
    text: str


@dataclass(frozen=True)
class ScoredCandidate:
    id: str
    score: float
    rank: int


@dataclass(frozen=True)
class RerankResult:
    model: str
    results: tuple[ScoredCandidate, ...]
