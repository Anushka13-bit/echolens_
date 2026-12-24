import io
import json
import urllib.error
import urllib.request

import pytest

from pipeline.summarize import summarize


def test_request(monkeypatch):
    sent = {}

    def fake(request, timeout):
        sent.update(json.loads(request.data))
        return io.BytesIO(b'{"response": " ok "}')

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    assert summarize("bonjour", "fr") == "ok"
    assert sent["model"] == "mistral:latest" and sent["stream"] is False
    assert "'fr'" in sent["prompt"]


def test_ollama_down(monkeypatch):
    def fail(request, timeout):
        raise urllib.error.URLError("refused")

    monkeypatch.setattr(urllib.request, "urlopen", fail)
    with pytest.raises(RuntimeError, match="Ollama"):
        summarize("hello")


def test_empty_text_makes_no_request(monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: pytest.fail("called"))
    with pytest.raises(RuntimeError):
        summarize("  ")


def test_asks_for_a_large_context(monkeypatch):
    sent = {}

    def fake(request, timeout):
        sent.update(json.loads(request.data))
        return io.BytesIO(b'{"response": "ok"}')

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    summarize("a" * 45_000)
    assert sent["options"]["num_ctx"] == 16384


def test_too_long_is_refused_not_cut(monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: pytest.fail("called"))
    with pytest.raises(RuntimeError, match="too long"):
        summarize("a" * 45_001)


def test_timeout_is_not_reported_as_ollama_down(monkeypatch):
    def slow(request, timeout):
        assert timeout == 1200
        raise TimeoutError

    monkeypatch.setattr(urllib.request, "urlopen", slow)
    with pytest.raises(RuntimeError, match="took too long"):
        summarize("hello")
