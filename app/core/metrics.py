"""Prometheus metrics and the log lines of the application. No label takes a value chosen by the caller."""

import logging

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

LOG = logging.getLogger("rerank_service")

# A 20-candidate request takes from tens of milliseconds to a second or two on CPU.
_LATENCY_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0)
_BATCH_BUCKETS = (1, 2, 5, 10, 20, 30, 50)


class Telemetry:
    """One registry per application."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.duration = Histogram(
            "rerank_request_duration_seconds",
            "Time spent answering POST /rerank",
            ["outcome"],
            buckets=_LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.batch_size = Histogram(
            "rerank_batch_size", "Candidates scored in one request", buckets=_BATCH_BUCKETS, registry=self.registry
        )
        self.errors = Counter("rerank_service_errors", "Error answers by code", ["code"], registry=self.registry)
        self.model_info = Gauge("rerank_model_info", "1 on the loaded model", ["model"], registry=self.registry)

    def request_finished(self, status_code: int, seconds: float) -> None:
        outcome = "ok" if status_code < 400 else "rejected" if status_code < 500 else "failed"
        self.duration.labels(outcome=outcome).observe(seconds)

    def error(self, code: str) -> None:
        self.errors.labels(code=code).inc()

    def scored(self, candidates: int, seconds: float) -> None:
        self.batch_size.observe(candidates)
        LOG.info("reranked", extra={"fields": {"candidates": candidates, "durationMs": round(seconds * 1000, 3)}})

    def model_loaded(self, model: str) -> None:
        self.model_info.clear()
        self.model_info.labels(model=model).set(1)

    def model_load_failed(self, error_type: str) -> None:
        LOG.warning("model load failed", extra={"fields": {"errorType": error_type}})

    def render(self) -> bytes:
        return generate_latest(self.registry)
