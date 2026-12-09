# shoplab-rerank-service

Servicio de **reranking con cross-encoder** de ShopLab Helpdesk (LAB-38, [ADR-0040](https://github.com/leandroAmariles/shoplab-helpdesk/blob/main/docs/adr/0040-servicio-de-reranking-cross-encoder.md)).
Recibe una pregunta y una lista de fragmentos candidatos y devuelve cada fragmento con la puntuación que le da un modelo
cross-encoder, de mayor a menor. No guarda nada y no decide: el chat (`shoplab-chat-service`) elige cuántos candidatos envía,
cuántos conserva y qué hace si este servicio falla.

- Python 3.12, FastAPI, `torch` (CPU) y `transformers`.
- Modelo: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (multilingüe, Apache-2.0), con la revisión fijada por hash. Los pesos
  van **dentro de la imagen**; en ejecución no se descarga nada ni se puede cargar otro modelo.
- Contrato: `shoplab-contracts/openapi/rerank/v1/rerank-api.yaml`; `openapi.json` es el que exporta este servicio y una prueba
  comprueba que está al día.

## API

| Operación | Descripción |
|---|---|
| `POST /rerank` | `{query, candidates:[{id,text}], topN?}` → `{model, results:[{id,score,rank}]}` ordenado por `score` descendente |
| `GET /health/live` | Vida del proceso |
| `GET /health/ready` | `200` con el modelo cargado; `503 {"status":"DOWN","reason":"LOADING\|LOAD_FAILED"}` si no |
| `GET /metrics` | Prometheus (`rerank_request_duration_seconds`, `rerank_batch_size`, `rerank_service_errors_total`, `rerank_model_info`) |

La puntuación es el logit del modelo: sirve para ordenar dentro de una solicitud, no para compararse con otras ni con un
umbral de similitud. Los errores son `{code, message, detail?}` con `SLHD_RERANK_00001..00004`. Ni los logs, ni las métricas ni
los errores contienen el texto de la pregunta o de los fragmentos.

## Configuración

| Variable | Defecto | Qué es |
|---|---|---|
| `RERANK_MODEL_NAME` / `RERANK_MODEL_REVISION` | el modelo y commit anteriores | Modelo y revisión (la imagen descarga estos al construirse) |
| `RERANK_MAX_CANDIDATES` | 50 | Candidatos por solicitud |
| `RERANK_MAX_TEXT_LENGTH` / `RERANK_MAX_QUERY_LENGTH` | 8000 / 2000 | Caracteres por fragmento / por pregunta |
| `RERANK_MAX_BODY_BYTES` | 1048576 | Tamaño máximo del cuerpo |
| `RERANK_BATCH_SIZE` | 16 | Pares por lote del modelo |
| `RERANK_MAX_TOKENS` | 512 | Tokens por par (los textos más largos se truncan) |
| `RERANK_TORCH_THREADS` | 0 | Hilos de `torch` (0 = los de `torch`) |

## Ejecutar y probar

```bash
uv sync --frozen
uv run uvicorn app.main:app --port 8087        # la primera vez descarga el modelo (~0,5 GB) a ~/.cache/huggingface
uv run ruff check . && uv run pytest           # el modelo es un doble; cobertura >= 80
RERANK_REAL_MODEL=1 uv run pytest -m real_model --no-cov    # con el modelo real
uv run python -m app.openapi_export            # regenera openapi.json
```

Desde el repositorio `shoplab-helpdesk`: `make rerank-service` construye la imagen y la levanta en `http://localhost:8087`.
