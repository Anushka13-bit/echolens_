from pipeline.transcribe import load, transcribe


def test_speech(say):
    text, language = transcribe(say("hello world, this is a test"), load())
    assert "hello" in text.lower()
    assert language == "en"
