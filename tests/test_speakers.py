import numpy as np

from pipeline.speakers import People, load


def test_voices_are_told_apart(say):
    people = People(load())
    names = [people.name(say(text, voice)) for text, voice in (
        ("The budget is nine lakh and the launch is on Friday.", "Samantha"),
        ("I think we should move the launch to Monday instead.", "Daniel"),
        ("Fine, I will tell the design team this afternoon.", "Samantha"))]
    assert names == ["Person 1", "Person 2", "Person 1"]


def test_short_audio_never_adds_a_person():
    prints = iter([[1.0, 0.0], [0.0, 1.0]])
    people = People(lambda clip: np.array(next(prints)))
    assert people.name(np.zeros(32_000, "float32")) == "Person 1"
    assert people.name(np.zeros(8_000, "float32")) == "Person 1"
