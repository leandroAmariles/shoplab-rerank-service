import pytest

from app.application.model_state import ModelHolder
from app.application.rerank import RerankCandidates
from app.core.metrics import Telemetry
from app.domain.errors import InternalError, ModelUnavailableError
from app.domain.models import Candidate
from tests.conftest import FakeCrossEncoder

ABC = [Candidate("a", "uno"), Candidate("b", "dos"), Candidate("c", "tres")]


def use_case(encoder: FakeCrossEncoder | None) -> RerankCandidates:
    telemetry = Telemetry()
    holder = ModelHolder(lambda: encoder, telemetry)
    if encoder is not None:
        holder.load()
    return RerankCandidates(holder, telemetry)


def test_it_orders_by_score_descending_and_ranks_from_one():
    result = use_case(FakeCrossEncoder([0.5, 2.0, -1.0]))("q", ABC, None)

    assert [(item.id, item.rank) for item in result.results] == [("b", 1), ("a", 2), ("c", 3)]
    assert [item.score for item in result.results] == [2.0, 0.5, -1.0]
    assert result.model == "fake-model@test"


def test_equal_scores_keep_the_arrival_order():
    result = use_case(FakeCrossEncoder([1.0, 1.0, 1.0]))("q", ABC, None)

    assert [item.id for item in result.results] == ["a", "b", "c"]


@pytest.mark.parametrize("top_n,expected", [(1, 1), (3, 3), (10, 3)])
def test_top_n_keeps_the_best_and_never_more_than_there_are(top_n, expected):
    result = use_case(FakeCrossEncoder([0.1, 0.3, 0.2]))("q", ABC, top_n)

    assert len(result.results) == expected
    assert result.results[0].id == "b"


def test_the_encoder_receives_the_query_and_the_texts_in_arrival_order():
    encoder = FakeCrossEncoder()

    use_case(encoder)("pregunta", ABC, None)

    assert encoder.calls == [("pregunta", ["uno", "dos", "tres"])]


def test_without_a_model_it_is_unavailable():
    with pytest.raises(ModelUnavailableError):
        use_case(None)("q", ABC, None)


@pytest.mark.parametrize("scores", [[1.0, float("nan"), 2.0], [1.0, float("inf"), 2.0], [1.0, 2.0]])
def test_a_broken_model_is_an_internal_error(scores):
    with pytest.raises(InternalError):
        use_case(FakeCrossEncoder(scores))("q", ABC, None)
