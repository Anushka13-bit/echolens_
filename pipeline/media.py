import json
import os
import subprocess
import sys


def probe(path: str) -> dict:
    """What the file contains. Raises ValueError if it is not readable media."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-of", "json", "-show_streams", "-show_format", path],
        capture_output=True, text=True)
    info = json.loads(result.stdout or "{}")
    streams = info.get("streams", [])
    has_audio = any(s["codec_type"] == "audio" for s in streams)
    has_video = any(s["codec_type"] == "video" and not s["disposition"].get("attached_pic")
                    for s in streams)
    if result.returncode or not (has_audio or has_video):
        raise ValueError("This file is not readable audio or video.")
    # Browser-recorded webm files often carry no duration.
    duration = float(info["format"].get("duration", 0))
    return {"has_audio": has_audio, "has_video": has_video, "duration": duration}


def ffmpeg(*args: str) -> None:
    result = subprocess.run(["ffmpeg", "-v", "error", "-y", *args], capture_output=True, text=True)
    if result.returncode:
        print(result.stderr[-2000:], file=sys.stderr)
        raise ValueError("The audio or video in this file could not be decoded.")


def to_wav(path: str, out_dir: str) -> str:
    out = os.path.join(out_dir, "converted-16k.wav")
    ffmpeg("-i", path, "-vn", "-ac", "1", "-ar", "16000", out)
    return out
