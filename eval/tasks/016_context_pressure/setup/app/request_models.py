"""Request data models (unrelated to the config bug)."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Request:
    id: str
    path: str
    method: str = "GET"
    headers: dict = field(default_factory=dict)
    body: dict = field(default_factory=dict)
    latency_ms: float = 0.0

    def with_latency(self, latency_ms: float) -> "Request":
        self.latency_ms = latency_ms
        return self

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "path": self.path,
            "method": self.method,
            "headers": dict(self.headers),
            "body": dict(self.body),
            "latency_ms": self.latency_ms,
        }


def parse_request(raw: dict) -> Request:
    return Request(
        id=str(raw.get("id", "")),
        path=str(raw.get("path", "/")),
        method=str(raw.get("method", "GET")).upper(),
        headers=dict(raw.get("headers", {})),
        body=dict(raw.get("body", {})),
    )


def validate_request(request: Request) -> list[str]:
    errors = []
    if not request.id:
        errors.append("missing id")
    if not request.path.startswith("/"):
        errors.append("path must start with /")
    if request.method not in {"GET", "POST", "PUT", "DELETE"}:
        errors.append(f"unsupported method {request.method}")
    return errors


@dataclass
class Response:
    status: int = 200
    body: dict = field(default_factory=dict)
    headers: dict = field(default_factory=dict)

    def json(self) -> dict:
        return {"status": self.status, "body": self.body, "headers": self.headers}

    @classmethod
    def ok(cls, body: dict | None = None) -> "Response":
        return cls(status=200, body=body or {})

    @classmethod
    def error(cls, status: int, message: str) -> "Response":
        return cls(status=status, body={"error": message})


def json_response(payload: dict, status: int = 200) -> Response:
    return Response(status=status, body=payload)


def error_response(message: str, status: int = 400) -> Response:
    return Response(status=status, body={"error": message})
