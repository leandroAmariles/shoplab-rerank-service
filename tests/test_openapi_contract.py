"""openapi.json is the published contract (specs/LAB-38, FR-007): the service must match it."""

import json
from pathlib import Path

from app.domain.errors import ERROR_CODES
from app.openapi_export import CONTRACT, render

REGENERATE = "uv run python -m app.openapi_export"


def contract() -> dict:
    return json.loads(Path(CONTRACT).read_text(encoding="utf-8"))


def resolve(schema: dict) -> dict:
    return contract()["components"]["schemas"][schema["$ref"].rsplit("/", 1)[-1]]


def test_the_versioned_contract_matches_the_service():
    assert Path(CONTRACT).read_text(encoding="utf-8") == render(), f"openapi.json is stale: run `{REGENERATE}`"


def test_it_publishes_the_routes_of_the_contract_and_not_the_metrics():
    assert set(contract()["paths"]) == {"/rerank", "/health/live", "/health/ready"}


def test_every_error_answer_uses_the_error_schema():
    responses = contract()["paths"]["/rerank"]["post"]["responses"]

    assert set(responses) == {"200", "413", "422", "500", "503"}
    for status in ("413", "422", "500", "503"):
        assert responses[status]["content"]["application/json"]["schema"]["$ref"].endswith("/ErrorResponse")


def test_the_error_codes_of_the_contract_are_the_ones_of_the_service():
    assert contract()["components"]["schemas"]["ErrorResponse"]["properties"]["code"]["enum"] == list(ERROR_CODES)


def test_the_limits_are_declared():
    body = contract()["paths"]["/rerank"]["post"]["requestBody"]["content"]["application/json"]["schema"]
    request = resolve(body)
    candidates = request["properties"]["candidates"]
    candidate = resolve(candidates["items"])

    assert (candidates["minItems"], candidates["maxItems"]) == (1, 50)
    assert candidate["properties"]["text"]["maxLength"] == 8000
    assert candidate["properties"]["id"]["maxLength"] == 64
    assert request["properties"]["query"]["maxLength"] == 2000
    assert request["required"] == ["query", "candidates"]
    assert request["additionalProperties"] is False
    assert candidate["additionalProperties"] is False
