MODEL = "pyannote/speaker-diarization-3.1"
TERMS = ("Accept the terms at https://huggingface.co/pyannote/speaker-diarization-3.1 and "
         "https://huggingface.co/pyannote/segmentation-3.0")


def load_diarizer(token):
    if not token:
        raise ValueError("Speaker labels need HUGGINGFACE_TOKEN in the .env file. " + TERMS)
    from pyannote.audio import Pipeline
    try:
        pipeline = Pipeline.from_pretrained(MODEL, use_auth_token=token)
    except Exception as error:
        raise ValueError(f"Could not load the speaker model ({error}). {TERMS}") from error
    if pipeline is None:  # pyannote returns None for a gated model
        raise ValueError("The speaker model is not accessible with this token. " + TERMS)
    return pipeline


def diarize(wav: str, pipeline):
    return [(turn.start, turn.end, speaker)
            for turn, _, speaker in pipeline(wav).itertracks(yield_label=True)]


def align(segments, turns):
    """Give each segment the speaker who talks over most of it."""
    out = []
    for segment in segments:
        overlap = {}
        for start, end, speaker in turns:
            shared = min(end, segment["end"]) - max(start, segment["start"])
            if shared > 0:
                overlap[speaker] = overlap.get(speaker, 0) + shared
        out.append({**segment, "speaker": max(overlap, key=overlap.get) if overlap else "Unknown"})
    return out
