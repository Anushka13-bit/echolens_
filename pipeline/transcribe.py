from faster_whisper import WhisperModel, decode_audio
from faster_whisper.vad import VadOptions, get_speech_timestamps


def load():
    return WhisperModel("small", device="cpu", compute_type="int8")


def transcribe(wav: str, model):
    """Returns (segments, language code); ([], None) if there is no speech."""
    # faster-whisper 1.0.3 crashes on language detection when its VAD removes everything.
    if not get_speech_timestamps(decode_audio(wav), VadOptions()):
        return [], None
    segments, info = model.transcribe(wav, beam_size=5, vad_filter=True)
    out = [{"start": float(s.start), "end": float(s.end), "text": s.text.strip()} for s in segments]
    return out, info.language
