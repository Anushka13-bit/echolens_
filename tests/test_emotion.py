import numpy as np

from pipeline.emotion import detect, load


def test_short_audio_is_skipped():
    assert detect(np.zeros(15_999, "float32"), model=None) is None


def test_one_second_gets_an_emotion(say):
    assert detect(say("this is a test of my voice"), load()) in {"happy", "angry", "sad", "neutral"}
