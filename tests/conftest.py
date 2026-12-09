"""Doubles and helpers shared by the tests: the model is never loaded in CI (Constitution IV)."""

from collections.abc import Callable, Iterator, Sequence

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


class FakeCrossEncoder:
    """Deterministic: a text scores the number of query words it contains, unless the scores are given."""

    def __init__(self, scores: Sequence[float] | None = None, model_id: str = "fake-model@test"):
        self._scores = list(scores) if scores is not None else None
        self._model_id = model_id
        self.calls: list[tuple[str, list[str]]] = []

    @property
    def model_id(self) -> str:
        return self._model_id

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        self.calls.append((query, list(texts)))
        if self._scores is not None:
            return list(self._scores)
        words = set(query.lower().split())
        return [float(len(words & set(text.lower().split()))) for text in texts]


def candidates(*texts: str) -> list[dict]:
    return [{"id": str(index), "text": text} for index, text in enumerate(texts)]


@pytest.fixture
def encoder() -> FakeCrossEncoder:
    return FakeCrossEncoder()


@pytest.fixture
def make_client() -> Iterator[Callable[..., TestClient]]:
    """Builds a started application and waits until its model has been loaded (or has failed to)."""
    opened: list[TestClient] = []

    def build(factory: Callable | None = None, settings: Settings | None = None, wait: bool = True) -> TestClient:
        app = create_app(settings or Settings(), factory)
        client = TestClient(app, raise_server_exceptions=False)
        client.__enter__()
        opened.append(client)
        if wait:
            assert app.state.models.wait_until_settled(5)
        return client

    yield build
    for client in opened:
        client.__exit__(None, None, None)


@pytest.fixture
def client(make_client, encoder) -> TestClient:
    return make_client(lambda: encoder)
