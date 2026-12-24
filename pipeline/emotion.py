import torch
import torchaudio
from transformers import AutoModelForAudioClassification, Wav2Vec2FeatureExtractor

MODEL = "superb/wav2vec2-base-superb-er"
LABELS = {"neu": "neutral", "hap": "happy", "ang": "angry", "sad": "sad"}


def load():
    return (Wav2Vec2FeatureExtractor.from_pretrained(MODEL),
            AutoModelForAudioClassification.from_pretrained(MODEL).eval())


def tag(wav: str, segments, model):
    """Add an emotion to each segment of a 16 kHz mono wav; None if under 1 s."""
    extractor, classifier = model
    waveform, rate = torchaudio.load(wav)
    out = []
    for segment in segments:
        clip = waveform[0, int(segment["start"] * rate):int(segment["end"] * rate)]
        emotion = None
        if len(clip) >= rate:
            inputs = extractor(clip.numpy(), sampling_rate=rate, return_tensors="pt")
            with torch.no_grad():
                best = classifier(**inputs).logits.argmax(-1).item()
            emotion = LABELS[classifier.config.id2label[best]]
        out.append({**segment, "emotion": emotion})
    return out
