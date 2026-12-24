import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import server


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(server, "model", lambda name: None)
    monkeypatch.setattr(server.transcribe, "transcribe", lambda audio, model: ("hello", "en"))
    monkeypatch.setattr(server.emotion, "detect", lambda audio, model: "happy")
    monkeypatch.setattr(server.speakers.People, "name", lambda self, audio: "Person 1")
    monkeypatch.setattr(server, "summarize", lambda text, language: f"{language}|{text}")
    return TestClient(server.app, base_url="http://localhost")


def talk(client, audio):
    with client.websocket_connect("ws://localhost/ws") as ws:
        messages = [ws.receive_json()]
        ws.send_bytes((audio * 32767).astype("<i2").tobytes())
        ws.send_text("stop")
        while messages[-1]["type"] != "done":
            messages.append(ws.receive_json())
    return messages


def test_session(client, say):
    messages = talk(client, say("hello there my friend"))
    assert [m["type"] for m in messages] == ["ready", "line", "summary", "done"]
    line = messages[1]
    assert (line["speaker"], line["emotion"], line["text"]) == ("Person 1", "happy", "hello")
    assert 0 <= line["start"] < line["end"]
    assert messages[2]["text"] == "en|Person 1: hello"


def test_failed_steps_are_noted_once_and_keep_the_line(client, say, monkeypatch):
    def broken(*args):
        raise RuntimeError("no luck")

    monkeypatch.setattr(server.emotion, "detect", broken)
    monkeypatch.setattr(server, "summarize", broken)
    pause = np.zeros(16_000, "float32")
    messages = talk(client, np.concatenate([say("hello there"), pause, say("hello again")]))
    assert [m["emotion"] for m in messages if m["type"] == "line"] == [None, None]
    assert [m["text"] for m in messages if m["type"] == "note"] == [
        "Emotion: no luck", "Summary: no luck"]


def test_silence_has_no_summary(client):
    messages = talk(client, np.zeros(32_000, "float32"))
    assert [m["type"] for m in messages] == ["ready", "note", "done"]


def test_other_websites_are_refused(client):
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("ws://localhost/ws", headers={"origin": "https://evil.example"}):
            pass
    assert client.post("/lips", headers={"origin": "https://evil.example"}).status_code == 403
    assert TestClient(server.app, base_url="http://evil.example").post("/lips").status_code == 400


def test_lips(client, monkeypatch):
    monkeypatch.setattr(server.lipread, "read_lips", lambda path, model: open(path).read())
    assert client.post("/lips", content=b"clip").json() == {"text": "clip"}

    def no_face(path, model):
        raise ValueError("No face found in the video.")

    monkeypatch.setattr(server.lipread, "read_lips", no_face)
    reply = client.post("/lips", content=b"clip")
    assert (reply.status_code, reply.json()["detail"]) == (422, "No face found in the video.")
