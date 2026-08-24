"""Tiny middleware chain (unrelated to the config bug)."""

from collections.abc import Callable


class Middleware:
    def __init__(self, name: str):
        self.name = name

    def before(self, request: dict) -> dict:
        return request

    def after(self, request: dict, response: dict) -> dict:
        return response


class LoggingMiddleware(Middleware):
    def __init__(self, logger=None):
        super().__init__("logging")
        self._log = logger or (lambda msg: None)

    def before(self, request: dict) -> dict:
        self._log(f"request {request.get('id')} started")
        return request

    def after(self, request: dict, response: dict) -> dict:
        self._log(f"request {request.get('id')} finished: {response.get('status')}")
        return response


class AuthMiddleware(Middleware):
    def __init__(self, required: bool = True):
        super().__init__("auth")
        self._required = required

    def before(self, request: dict) -> dict:
        if self._required and not request.get("token"):
            request["auth_error"] = "missing token"
        return request

    def after(self, request: dict, response: dict) -> dict:
        if request.get("auth_error"):
            response["status"] = 401
            response["body"] = {"error": request["auth_error"]}
        return response


class TimeoutMiddleware(Middleware):
    def __init__(self, timeout_ms: int = 1000):
        super().__init__("timeout")
        self._timeout_ms = timeout_ms

    def after(self, request: dict, response: dict) -> dict:
        if response.get("latency_ms", 0) > self._timeout_ms:
            response["status"] = 504
            response["body"] = {"error": "timeout"}
        return response


class RetryMiddleware(Middleware):
    def __init__(self, max_attempts: int = 3, retryable: tuple = (502, 503, 504)):
        super().__init__("retry")
        self._max_attempts = max_attempts
        self._retryable = retryable

    def after(self, request: dict, response: dict) -> dict:
        attempts = request.get("_retry_count", 0)
        while (
            response.get("status") in self._retryable
            and attempts < self._max_attempts
        ):
            attempts += 1
            request["_retry_count"] = attempts
            response = self._handler(request)
            response["retries"] = attempts
        return response

    def bind(self, handler):
        self._handler = handler
        return self


def run_chain(chain: list[Middleware], request: dict, handler: Callable) -> dict:
    req = dict(request)
    for middleware in chain:
        req = middleware.before(req)
    response = handler(req)
    for middleware in reversed(chain):
        if isinstance(middleware, RetryMiddleware):
            middleware.bind(handler)
        response = middleware.after(req, response)
    return response
