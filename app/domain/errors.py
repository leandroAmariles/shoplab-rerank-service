"""Typed errors: each one carries the stable code and HTTP status the API answers with (contracts/rerank-api.md)."""


class ServiceError(Exception):
    code = "SLHD_RERANK_00004"
    status_code = 500
    message = "Unexpected error"

    def __init__(self, detail: str | None = None):
        super().__init__(self.message)
        self.detail = detail


class PayloadTooLargeError(ServiceError):
    code = "SLHD_RERANK_00001"
    status_code = 413
    message = "Request body too large"


class InvalidRequestError(ServiceError):
    code = "SLHD_RERANK_00002"
    status_code = 422
    message = "Invalid request"


class ModelUnavailableError(ServiceError):
    code = "SLHD_RERANK_00003"
    status_code = 503
    message = "No model is loaded"


class InternalError(ServiceError):
    pass


ERROR_CODES: tuple[str, ...] = tuple(
    error.code for error in (PayloadTooLargeError, InvalidRequestError, ModelUnavailableError, InternalError)
)
