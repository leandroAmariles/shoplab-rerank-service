import threading

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from tests.conftest import FakeCrossEncoder


def test_live_is_always_up(make_client):
    client = make_client(lambda: (_ for _ in ()).throw(RuntimeError("boom")))

    assert client.get("/health/live").json() == {"status": "UP"}


def test_ready_says_loading_until_the_model_is_there_and_then_up():
    release = threading.Event()

    def slow():
        release.wait(5)
        return FakeCrossEncoder()

    app = create_app(Settings(), slow)
    with TestClient(app) as client:
        loading = client.get("/health/ready")
        assert loading.status_code == 503
        assert loading.json() == {"status": "DOWN", "reason": "LOADING"}

        release.set()
        assert app.state.models.wait_until_settled(5)
        ready = client.get("/health/ready")
        assert ready.status_code == 200
        assert ready.json() == {"status": "UP", "model": "fake-model@test"}


def test_a_failed_load_is_reported_and_not_retried(make_client):
    attempts = []

    def failing():
        attempts.append(1)
        raise OSError("/secret/path is missing")

    client = make_client(failing)

    response = client.get("/health/ready")

    assert response.status_code == 503
    assert response.json() == {"status": "DOWN", "reason": "LOAD_FAILED"}
    assert "/secret/path" not in response.text
    assert len(attempts) == 1


def test_the_loaded_model_is_in_the_metrics(client):
    assert 'rerank_model_info{model="fake-model@test"} 1.0' in client.get("/metrics").text
