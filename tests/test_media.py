import wave

import pytest
from conftest import TONE, VIDEO

from pipeline.media import probe, to_wav


def kinds(path):
    info = probe(path)
    return info["has_audio"], info["has_video"]


def test_audio_only(make):
    assert kinds(make("a.mp3", *TONE, "-t", "1")) == (True, False)


def test_silent_video(make):
    assert kinds(make("v.mp4", *VIDEO, "-t", "1")) == (False, True)


def test_video_with_sound(make):
    assert kinds(make("av.mp4", *VIDEO, *TONE, "-t", "1")) == (True, True)


def test_cover_art_is_not_video(make):
    art = make("art.png", *VIDEO, "-frames:v", "1")
    mp3 = make("art.mp3", *TONE, "-i", art, "-t", "1", "-map", "0", "-map", "1", "-c:v", "copy")
    assert kinds(mp3) == (True, False)


def test_upload_named_like_the_output(make, tmp_path):
    out = to_wav(make("audio.wav", *TONE, "-t", "1"), str(tmp_path))
    with wave.open(out) as f:
        assert (f.getframerate(), f.getnchannels()) == (16000, 1)


def test_not_a_media_file(tmp_path):
    bad = tmp_path / "x.mp4"
    bad.write_text("hello")
    with pytest.raises(ValueError):
        probe(str(bad))
