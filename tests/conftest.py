import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

VIDEO = ["-f", "lavfi", "-i", "color=c=gray:s=320x240:r=30"]
TONE = ["-f", "lavfi", "-i", "sine=frequency=440"]


@pytest.fixture
def make(tmp_path):
    """make(name, *ffmpeg_args) -> path of a generated clip."""
    def _make(name, *args):
        path = str(tmp_path / name)
        subprocess.run(["ffmpeg", "-v", "error", "-y", *args, path], check=True)
        return path
    return _make


@pytest.fixture
def say(tmp_path):
    """say(text, voice) -> 16 kHz mono samples (macOS `say`)."""
    from faster_whisper import decode_audio

    def _say(text, voice="Samantha"):
        path = str(tmp_path / "speech.aiff")
        subprocess.run(["say", "-v", voice, "-o", path, text], check=True)
        return decode_audio(path)
    return _say
