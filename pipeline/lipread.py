"""Visual speech recognition with the Auto-AVSR model (non-commercial licence)."""
import os
import sys
import tempfile
from configparser import ConfigParser
from pathlib import Path

from pipeline.media import ffmpeg, probe

VSR = Path(__file__).resolve().parent.parent / "vendor" / "vsr"
CONFIG = VSR / "configs" / "LRS3_V_WER19.1.ini"
MAX_SECONDS = 30
PATH_KEYS = ("model_path", "model_conf", "rnnlm", "rnnlm_conf")


def load():
    config = ConfigParser()
    config.read(CONFIG)
    if not CONFIG.exists() or not all((VSR / config["model"][k]).exists() for k in PATH_KEYS):
        raise ValueError("The lip-reading model is not installed. Run: sh setup.sh")
    for key in PATH_KEYS:
        config["model"][key] = str(VSR / config["model"][key])
    if str(VSR) not in sys.path:
        sys.path.insert(0, str(VSR))
    from pipelines.pipeline import InferencePipeline

    with tempfile.NamedTemporaryFile("w", suffix=".ini") as resolved:
        config.write(resolved)
        resolved.flush()
        return InferencePipeline(resolved.name, detector="mediapipe", face_track=True, device="cpu")


def read_lips(video_path: str, model) -> str:
    too_long = f"Lip reading works on clips of up to {MAX_SECONDS} seconds."
    if probe(video_path)["duration"] > MAX_SECONDS:
        raise ValueError(too_long)
    with tempfile.TemporaryDirectory() as folder:
        clip = os.path.join(folder, "25fps.mp4")
        # The model assumes 25 fps. It holds every frame in memory, so cap the height at 480.
        ffmpeg("-i", video_path, "-an", "-r", "25", "-vf", "scale=-2:'trunc(min(480,ih)/2)*2'",
               "-pix_fmt", "yuv420p", clip)
        if probe(clip)["duration"] > MAX_SECONDS + 0.1:  # source had no duration header
            raise ValueError(too_long)
        try:
            return model(clip)
        except AssertionError as error:  # raised by the upstream face detector
            raise ValueError("No face found in the video.") from error
