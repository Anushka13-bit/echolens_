"""Cut a live 16 kHz audio stream into utterances at pauses."""
import numpy as np
from faster_whisper.vad import VadOptions, get_speech_timestamps

RATE = 16_000
MAX_SAMPLES = 12 * RATE  # shortcut: non-stop speech is cut here, maybe mid-word
VAD = VadOptions(min_silence_duration_ms=500, speech_pad_ms=100)


class Utterances:
    def __init__(self):
        self.buffer = np.zeros(0, "float32")
        self.dropped = 0  # samples already removed from the front of the buffer
        self.unchecked = 0

    def feed(self, samples):
        """Returns the utterances that just finished, as (start in seconds, samples)."""
        self.buffer = np.concatenate([self.buffer, samples])
        self.unchecked += len(samples)
        return self._cut() if self.unchecked >= RATE // 2 else []

    def flush(self):
        return self._cut(final=True)

    def _cut(self, final=False):
        self.unchecked = 0
        size = len(self.buffer)
        speech = get_speech_timestamps(self.buffer, VAD) if size else []
        # Speech still going on reaches the end of the buffer.
        if speech and speech[-1]["end"] >= size and not final and size < MAX_SAMPLES:
            keep_from = speech.pop()["start"]
        else:
            # Keep a little silence, in case a word is just starting.
            keep_from = max(speech[-1]["end"] if speech else 0, size - RATE // 2)
        done = [((self.dropped + s["start"]) / RATE, self.buffer[s["start"]:s["end"]])
                for s in speech]
        self.buffer = self.buffer[keep_from:]
        self.dropped += keep_from
        return done
