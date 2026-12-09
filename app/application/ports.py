"""What the use cases need from the outside."""

from collections.abc import Sequence
from typing import Protocol


class CrossEncoder(Protocol):
    """Scores how well each text answers the query. A higher score is a better answer; the scale is the model's own."""

    @property
    def model_id(self) -> str: ...

    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...
