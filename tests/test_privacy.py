"""FR-006: neither the question nor the fragments reach the logs, the metrics or the error details."""

import json
import logging

from tests.conftest import FakeCrossEncoder

MARKER = "MARCADOR-PRIVADO-9137"
BODY = {"query": f"{MARKER} reembolso", "candidates": [{"id": "0", "text": f"texto {MARKER}"}]}


def logged(caplog) -> str:
    lines = []
    for record in caplog.records:
        lines.append(record.getMessage() + json.dumps(getattr(record, "fields", {}), default=str))
        if record.exc_info:
            lines.append(str(record.exc_info[1]))
    return "\n".join(lines)


def test_a_normal_request_leaves_no_text_behind(client, caplog):
    with caplog.at_level(logging.DEBUG):
        client.post("/rerank", json=BODY)

    assert caplog.records
    assert MARKER not in logged(caplog)
    assert MARKER not in client.get("/metrics").text


def test_a_rejected_request_leaves_no_text_behind(client, caplog):
    with caplog.at_level(logging.DEBUG):
        response = client.post("/rerank", json={**BODY, "topN": 0, MARKER: 1})

    assert response.status_code == 422
    assert MARKER not in response.text
    assert MARKER not in logged(caplog)


def test_an_unexpected_error_logs_the_type_and_never_the_message(make_client, capsys):
    class Exploding(FakeCrossEncoder):
        def score(self, query, texts):
            raise RuntimeError(f"failed with {texts[0]}")

    # The application installs its own log handler on stderr, so that is what is read.
    client = make_client(lambda: Exploding())
    response = client.post("/rerank", json=BODY)
    written = capsys.readouterr().err

    assert response.status_code == 500
    assert MARKER not in response.text
    assert "RuntimeError" in written
    assert MARKER not in written
