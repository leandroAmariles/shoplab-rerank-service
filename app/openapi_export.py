"""Writes openapi.json, the contract of the service, with the default limits: `uv run python -m app.openapi_export`."""

import json
from pathlib import Path

from app.core.config import Settings
from app.main import create_app

CONTRACT = Path(__file__).resolve().parents[1] / "openapi.json"


def _no_model():
    raise NotImplementedError("the schema does not need a model; nothing is loaded without the lifespan")


def render() -> str:
    # model_construct: the documented defaults, whatever the environment of whoever exports it.
    schema = create_app(Settings.model_construct(), _no_model).openapi()
    return json.dumps(schema, indent=2, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    CONTRACT.write_text(render(), encoding="utf-8", newline="\n")
