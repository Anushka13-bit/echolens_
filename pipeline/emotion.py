import torch
from transformers import AutoModelForAudioClassification, Wav2Vec2FeatureExtractor

MODEL = "superb/wav2vec2-base-superb-er"
LABELS = {"neu": "neutral", "hap": "happy", "ang": "angry", "sad": "sad"}
RATE = 16_000


def load():
    return (Wav2Vec2FeatureExtractor.from_pretrained(MODEL),
            AutoModelForAudioClassification.from_pretrained(MODEL).eval())


def detect(audio, model):
    """Emotion in 16 kHz samples; None under one second."""
    if len(audio) < RATE:
        return None
    extractor, classifier = model
    inputs = extractor(audio, sampling_rate=RATE, return_tensors="pt")
    with torch.no_grad():
        best = classifier(**inputs).logits.argmax(-1).item()
    return LABELS[classifier.config.id2label[best]]
