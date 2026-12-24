from conftest import TONE

from pipeline.media import to_wav
from pipeline.transcribe import load, transcribe


def test_speech(speech, tmp_path):
    segments, language = transcribe(to_wav(speech, str(tmp_path)), load())
    assert "hello" in " ".join(s["text"] for s in segments).lower()
    assert language == "en"


def test_silence_has_no_segments(make):
    silence = make("s.wav", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "2")
    assert transcribe(silence, load())[0] == []
