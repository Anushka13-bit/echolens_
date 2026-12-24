import numpy as np
import torch
from pyannote.audio import Inference, Model

RATE = 16_000
SAME_VOICE = 0.45  # cosine similarity; raise it if two people share a name


def load():
    """Returns a function: 16 kHz samples -> voice print."""
    inference = Inference(Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM"),
                          window="whole")
    return lambda audio: inference(
        {"waveform": torch.from_numpy(np.array(audio))[None], "sample_rate": RATE})


class People:
    """Names voices in the order they are first heard."""

    def __init__(self, voice_print):
        self.voice_print = voice_print
        self.voices = []  # one running sum of voice prints per person

    def name(self, audio) -> str:
        new = self.voice_print(audio)
        new = new / np.linalg.norm(new)
        scores = [float(new @ v / np.linalg.norm(v)) for v in self.voices]
        best = int(np.argmax(scores)) if scores else None
        clear = len(audio) >= RATE  # shorter clips are too unreliable to learn from
        if best is None or (clear and scores[best] < SAME_VOICE):
            self.voices.append(new)
            best = len(self.voices) - 1
        elif clear:
            self.voices[best] = self.voices[best] + new
        return f"Person {best + 1}"
