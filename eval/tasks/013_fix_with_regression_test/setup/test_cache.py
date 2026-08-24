from cache import Cache


def test_truthy_value_is_cached():
    cache = Cache()
    calls = []
    loader = lambda: calls.append(1) or 42
    assert cache.get("answer", loader) == 42
    assert cache.get("answer", loader) == 42
    assert len(calls) == 1
