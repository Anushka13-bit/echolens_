from faster_whisper import WhisperModel


def load():
    return WhisperModel("small", device="cpu", compute_type="int8")


def transcribe(audio, model):
    """16 kHz samples -> (text, language code)."""
    segments, info = model.transcribe(audio, beam_size=5)
    return " ".join(s.text.strip() for s in segments), info.language
