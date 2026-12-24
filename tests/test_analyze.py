from conftest import TONE, VIDEO

from pipeline.analyze import analyze

SEGMENT = {"start": 0.0, "end": 2.0, "text": "hello"}


def fail(message):
    def _fail(*args):
        raise ValueError(message)
    return _fail


def steps(**overrides):
    base = {
        "transcribe": lambda wav: ([dict(SEGMENT)], "en"),
        "speakers": lambda wav, segments: [{**s, "speaker": "A"} for s in segments],
        "emotion": lambda wav, segments: [{**s, "emotion": "sad"} for s in segments],
        "lips": lambda path: "lip words",
        "summarize": lambda text, language: f"summary of {text}",
    }
    return {**base, **overrides}


def test_silent_video_is_lip_read_only(make, tmp_path):
    out = analyze(make("v.mp4", *VIDEO, "-t", "1"), str(tmp_path), steps(transcribe=fail("called")))
    assert out["segments"] == [] and out["lips"] == "lip words"
    assert out["summary"] == "summary of lip words" and out["notes"] == []


def test_audio_is_not_lip_read(make, tmp_path):
    out = analyze(make("a.wav", *TONE, "-t", "2"), str(tmp_path), steps(lips=fail("called")))
    assert out["segments"][0]["speaker"] == "A" and out["segments"][0]["emotion"] == "sad"
    assert out["summary"] == "summary of A: hello" and out["notes"] == []


def test_failed_steps_keep_the_rest(make, tmp_path):
    out = analyze(make("a.wav", *TONE, "-t", "2"), str(tmp_path),
                  steps(speakers=fail("no token"), summarize=fail("no ollama")))
    assert out["segments"][0]["text"] == "hello" and out["segments"][0]["emotion"] == "sad"
    assert out["notes"] == ["Speakers: no token", "Summary: no ollama"]


def test_no_speech(make, tmp_path):
    out = analyze(make("a.wav", *TONE, "-t", "2"), str(tmp_path),
                  steps(transcribe=lambda wav: ([], None), summarize=fail("called")))
    assert out["summary"] == "" and out["notes"] == ["No speech found."]


def test_damaged_audio_track_keeps_lip_reading(make, tmp_path):
    path = make("av.mp4", *VIDEO, *TONE, "-t", "2")
    data = bytearray(open(path, "rb").read())
    start, end = data.find(b"mdat") + 4, data.find(b"moov") - 4
    data[start:end] = b"\xff" * (end - start)
    open(path, "wb").write(data)
    out = analyze(path, str(tmp_path), steps(transcribe=fail("called")))
    assert out["lips"] == "lip words"
    assert out["notes"] == ["Transcript: The audio or video in this file could not be decoded."]
