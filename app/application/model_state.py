"""Loads the cross-encoder in the background so the service is alive, and answers "not ready", meanwhile."""

import logging
import threading
from collections.abc import Callable

from app.application.ports import CrossEncoder
from app.core.metrics import Telemetry
from app.domain.models import UnavailableReason

LOG = logging.getLogger("rerank_service")


class ModelHolder:
    """The weights travel inside the image, so a failed load is permanent: it is reported, not retried (research R4)."""

    def __init__(self, factory: Callable[[], CrossEncoder], telemetry: Telemetry):
        self._factory = factory
        self._telemetry = telemetry
        self._encoder: CrossEncoder | None = None
        self._reason = UnavailableReason.LOADING
        self._settled = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self.load, name="model-loader", daemon=True)
        self._thread.start()

    def load(self) -> None:
        try:
            encoder = self._factory()
        except Exception as error:  # noqa: BLE001 - whatever the library raises, the service stays up and reports it
            # The type only: the message of a loading error can quote paths and addresses.
            self._reason = UnavailableReason.LOAD_FAILED
            self._telemetry.model_load_failed(type(error).__name__)
        else:
            self._encoder = encoder
            self._telemetry.model_loaded(encoder.model_id)
            LOG.info("model loaded", extra={"fields": {"model": encoder.model_id}})
        finally:
            self._settled.set()

    def wait_until_settled(self, timeout: float) -> bool:
        return self._settled.wait(timeout)

    def current(self) -> CrossEncoder | None:
        return self._encoder

    @property
    def reason(self) -> UnavailableReason:
        return self._reason
