import pytest
import requests

from src import ingest


class _Resp:
    def __init__(self, status, payload=None, headers=None):
        self.status_code, self._payload, self.headers = status, payload or {}, headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            err = requests.HTTPError(f"HTTP {self.status_code}")
            err.response = self
            raise err

    def json(self):
        return self._payload


def _script(monkeypatch, responses):
    """Make requests.get return the given responses in order (the last one repeats) and record the waits."""
    calls = {"n": 0, "sleeps": []}

    def fake_get(url, params=None, timeout=None):
        r = responses[min(calls["n"], len(responses) - 1)]
        calls["n"] += 1
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(ingest.requests, "get", fake_get)
    monkeypatch.setattr(ingest.time, "sleep", lambda s: calls["sleeps"].append(s))
    return calls


def test_rate_limit_is_retried_and_retry_after_is_respected(monkeypatch):
    calls = _script(monkeypatch, [_Resp(429, headers={"Retry-After": "7"}), _Resp(200, {"ok": 1})])
    assert ingest._get("http://x", {}) == {"ok": 1}
    assert calls["n"] == 2 and calls["sleeps"] == [7.0]


def test_server_errors_back_off_exponentially(monkeypatch):
    calls = _script(monkeypatch, [_Resp(503), _Resp(503), _Resp(200, {"ok": 1})])
    assert ingest._get("http://x", {}) == {"ok": 1}
    assert calls["sleeps"] == [10.0, 20.0]


def test_gives_up_after_all_attempts(monkeypatch):
    calls = _script(monkeypatch, [_Resp(429)])
    with pytest.raises(requests.HTTPError):
        ingest._get("http://x", {})
    assert calls["n"] == 5 and len(calls["sleeps"]) == 4


def test_client_errors_are_not_retried(monkeypatch):
    calls = _script(monkeypatch, [_Resp(400)])
    with pytest.raises(requests.HTTPError):
        ingest._get("http://x", {})
    assert calls["n"] == 1 and calls["sleeps"] == []


def test_connection_errors_are_retried(monkeypatch):
    calls = _script(monkeypatch, [requests.ConnectionError("down"), _Resp(200, {"ok": 1})])
    assert ingest._get("http://x", {}) == {"ok": 1}
    assert calls["n"] == 2