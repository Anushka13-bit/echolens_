import numpy as np

from pipeline.live import MAX_SAMPLES, Utterances


def stream(cutter, audio, size=4096):
    out = []
    for i in range(0, len(audio), size):
        out += cutter.feed(audio[i:i + size])
    return out


def test_cuts_at_pauses(say):
    silence = np.zeros(16_000, "float32")
    one, two = say("the first sentence is here"), say("and this is the second one")
    cutter = Utterances()
    got = stream(cutter, np.concatenate([silence, one, silence, two, silence]))
    assert len(got) == 2 and cutter.flush() == []
    assert 0.8 < got[0][0] < 1.4
    assert abs(got[1][0] - (2 + len(one) / 16_000)) < 0.4


def test_stop_mid_sentence_keeps_the_words(say):
    cutter = Utterances()
    audio = say("this sentence stops without a pause")[:24_000]
    assert stream(cutter, audio) == []
    assert len(cutter.flush()) == 1


def test_silence_gives_nothing_and_does_not_pile_up():
    cutter = Utterances()
    assert stream(cutter, np.zeros(160_000, "float32")) == [] and cutter.flush() == []
    assert len(cutter.buffer) <= 16_000


def test_nonstop_speech_is_cut(say):
    talk = np.concatenate([say("we keep talking and talking without any break at all")] * 8)
    got = stream(Utterances(), talk)
    assert got and all(len(audio) <= MAX_SAMPLES + 16_000 for _, audio in got)
