import pytest

from tests.conftest import FakeCrossEncoder, candidates

BODY = {"query": "reembolso tarjeta", "candidates": candidates("envios remotos", "reembolso a tarjeta credito")}


def test_it_answers_with_the_contract_shape_and_the_best_first(client):
    response = client.post("/rerank", json=BODY)

    assert response.status_code == 200
    assert response.json() == {
        "model": "fake-model@test",
        "results": [{"id": "1", "score": 2.0, "rank": 1}, {"id": "0", "score": 0.0, "rank": 2}],
    }


def test_top_n_limits_the_results(client):
    response = client.post("/rerank", json={**BODY, "topN": 1})

    assert [item["id"] for item in response.json()["results"]] == ["1"]


def test_the_limits_are_inclusive(client):
    many = {"query": "q", "candidates": [{"id": str(index), "text": "t"} for index in range(50)]}

    assert client.post("/rerank", json=many).status_code == 200
    many["candidates"].append({"id": "50", "text": "t"})
    assert client.post("/rerank", json=many).status_code == 422


@pytest.mark.parametrize(
    "body",
    [
        {**BODY, "query": ""},
        {**BODY, "query": "  \t\n"},
        {**BODY, "query": "\x00\x07"},
        {**BODY, "query": "x" * 2001},
        {**BODY, "candidates": []},
        {**BODY, "candidates": [{"id": "a", "text": "t"}, {"id": "a", "text": "u"}]},
        {**BODY, "candidates": [{"id": "", "text": "t"}]},
        {**BODY, "candidates": [{"id": "x" * 65, "text": "t"}]},
        {**BODY, "candidates": [{"id": "a", "text": ""}]},
        {**BODY, "candidates": [{"id": "a", "text": "x" * 8001}]},
        {**BODY, "candidates": [{"id": "a", "text": "   "}]},
        {**BODY, "candidates": [{"id": "a"}]},
        {**BODY, "candidates": [{"id": 1, "text": "t"}]},
        {**BODY, "topN": 0},
        {**BODY, "topN": -2},
        {**BODY, "topN": "2"},
        {**BODY, "topN": True},
        {**BODY, "extra": 1},
        {"candidates": BODY["candidates"]},
        {"query": "q"},
    ],
)
def test_an_invalid_request_is_rejected_without_running_the_model(client, encoder, body):
    response = client.post("/rerank", json=body)

    assert response.status_code == 422
    assert response.json()["code"] == "SLHD_RERANK_00002"
    assert encoder.calls == []


def test_the_detail_names_the_field_and_never_quotes_the_value(client):
    secret = "dato-del-cliente-123"
    response = client.post("/rerank", json={**BODY, "secret-field": secret, "candidates": [{"id": secret, "text": ""}]})

    detail = response.json()["detail"]
    assert "candidates[0].text" in detail
    assert secret not in response.text


def test_a_duplicate_id_is_named_without_quoting_it(client):
    twice = [{"id": "dup", "text": "a"}, {"id": "dup", "text": "b"}]

    response = client.post("/rerank", json={**BODY, "candidates": twice})

    assert "unique" in response.json()["detail"]
    assert "dup" not in response.json()["detail"]


def test_a_body_that_is_not_json_is_rejected(client):
    response = client.post("/rerank", content=b"{no", headers={"content-type": "application/json"})

    assert response.status_code == 422
    assert response.json()["code"] == "SLHD_RERANK_00002"


def test_an_oversized_body_is_rejected(client):
    response = client.post("/rerank", content=b"x" * (1024 * 1024 + 1), headers={"content-type": "application/json"})

    assert response.status_code == 413
    assert response.json()["code"] == "SLHD_RERANK_00001"
    assert response.headers["X-Request-Id"]


def test_an_oversized_body_without_a_declared_length_is_rejected(client):
    def chunks():
        for _ in range(1100):
            yield b"x" * 1024

    response = client.post("/rerank", content=chunks(), headers={"content-type": "application/json"})

    assert response.status_code == 413


def test_while_the_model_is_not_ready_it_answers_503_with_retry_after(make_client):
    client = make_client(lambda: (_ for _ in ()).throw(RuntimeError("boom")))

    response = client.post("/rerank", json=BODY)

    assert response.status_code == 503
    assert response.json()["code"] == "SLHD_RERANK_00003"
    assert response.headers["Retry-After"] == "5"


def test_a_broken_model_answers_500_without_details(make_client):
    client = make_client(lambda: FakeCrossEncoder([1.0]))

    response = client.post("/rerank", json={**BODY})

    assert response.status_code == 500
    assert response.json() == {"code": "SLHD_RERANK_00004", "message": "Unexpected error"}


def test_the_request_id_is_echoed_when_it_is_safe_and_replaced_when_it_is_not(client):
    echoed = client.post("/rerank", json=BODY, headers={"X-Request-Id": "eval-1:a"})
    replaced = client.post("/rerank", json=BODY, headers={"X-Request-Id": "has spaces and\ttext"})

    assert echoed.headers["X-Request-Id"] == "eval-1:a"
    assert replaced.headers["X-Request-Id"] != "has spaces and\ttext"
    assert replaced.headers["X-Request-Id"]


def test_the_metrics_count_the_requests_and_the_batch_size(client):
    client.post("/rerank", json=BODY)
    client.post("/rerank", json={**BODY, "query": ""})

    metrics = client.get("/metrics").text

    assert 'rerank_request_duration_seconds_count{outcome="ok"} 1.0' in metrics
    assert 'rerank_request_duration_seconds_count{outcome="rejected"} 1.0' in metrics
    assert "rerank_batch_size_sum 2.0" in metrics
    assert 'rerank_service_errors_total{code="SLHD_RERANK_00002"} 1.0' in metrics
