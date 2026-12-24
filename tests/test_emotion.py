from conftest import TONE

from pipeline.emotion import load, tag


def test_short_segments_are_skipped(make):
    wav = make("t.wav", *TONE, "-ar", "16000", "-ac", "1", "-t", "3")
    out = tag(wav, [{"start": 0, "end": 0.5}, {"start": 0.5, "end": 2.5}], load())
    assert out[0]["emotion"] is None
    assert out[1]["emotion"] in {"happy", "angry", "sad", "neutral"}
