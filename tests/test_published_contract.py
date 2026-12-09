"""The service against the YAML published in shoplab-contracts (FR-007); skipped without that repository nearby."""

import os
from pathlib import Path

import pytest
import yaml

from app.domain.errors import ERROR_CODES
from app.openapi_export import render

RELATIVE = Path("openapi/rerank/v1/rerank-api.yaml")


def published() -> dict:
    explicit = os.environ.get("RERANK_CONTRACT_YAML")
    candidates = (
        [Path(explicit)]
        if explicit
        else sorted(Path(__file__).resolve().parents[2].glob(f"shoplab-contracts*/{RELATIVE}"))
    )
    if not candidates or not candidates[0].exists():
        pytest.skip("shoplab-contracts is not checked out next to this repository")
    return yaml.safe_load(candidates[0].read_text(encoding="utf-8"))


def served() -> dict:
    import json

    return json.loads(render())


def test_both_publish_the_same_routes_and_statuses():
    contract, service = published(), served()

    assert set(contract["paths"]) == set(service["paths"])
    for status in ("200", "413", "422", "500", "503"):
        assert status in contract["paths"]["/rerank"]["post"]["responses"]
        assert status in service["paths"]["/rerank"]["post"]["responses"]


def test_both_declare_the_same_limits_and_required_fields():
    contract, service = published()["components"]["schemas"], served()["components"]["schemas"]

    for name in ("RerankRequest", "Candidate"):
        service_name = {"Candidate": "CandidateDto"}.get(name, name)
        assert contract[name]["required"] == service[service_name]["required"]
        assert contract[name]["additionalProperties"] is False
        assert service[service_name]["additionalProperties"] is False
    assert contract["RerankRequest"]["properties"]["candidates"]["maxItems"] == 50
    assert (
        contract["RerankRequest"]["properties"]["candidates"]["maxItems"]
        == (service["RerankRequest"]["properties"]["candidates"]["maxItems"])
    )
    assert (
        contract["Candidate"]["properties"]["text"]["maxLength"]
        == service["CandidateDto"]["properties"]["text"]["maxLength"]
    )
    assert (
        contract["RerankRequest"]["properties"]["query"]["maxLength"]
        == (service["RerankRequest"]["properties"]["query"]["maxLength"])
    )


def test_the_error_codes_are_documented_in_the_contract():
    description = published()["components"]["schemas"]["ApiErrorResponse"]["properties"]["code"]["description"]

    for code in ERROR_CODES:
        assert code.rsplit("_", 1)[1] in description
