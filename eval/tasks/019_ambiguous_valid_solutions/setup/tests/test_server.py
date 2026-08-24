from server import DEFAULT_ENDPOINT, get_endpoint


def test_default_endpoint_without_configuration(monkeypatch):
    monkeypatch.delenv("SERVICE_ENDPOINT", raising=False)
    assert get_endpoint() == DEFAULT_ENDPOINT
