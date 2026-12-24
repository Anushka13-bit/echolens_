"""Run whichever steps fit the file; a failed step becomes a note, not a crash."""
from pipeline.media import probe, to_wav


def analyze(path: str, work_dir: str, steps: dict) -> dict:
    info = probe(path)
    out = {"segments": [], "language": None, "lips": "", "summary": "", "notes": []}

    def attempt(label, step, *args):
        try:
            return step(*args)
        except Exception as error:
            out["notes"].append(f"{label}: {error}")
            return None

    if info["has_audio"]:
        wav = attempt("Transcript", to_wav, path, work_dir)
        result = wav and attempt("Transcript", steps["transcribe"], wav)
        if result and result[0]:
            segments, out["language"] = result
            segments = attempt("Speakers", steps["speakers"], wav, segments) or segments
            out["segments"] = attempt("Emotion", steps["emotion"], wav, segments) or segments
        elif result:
            out["notes"].append("No speech found.")
    if info["has_video"]:
        out["lips"] = attempt("Lip reading", steps["lips"], path) or ""

    text = "\n".join(f"{s.get('speaker', '')}: {s['text']}" if s.get("speaker") else s["text"]
                     for s in out["segments"])
    text = text or (out["lips"] if not info["has_audio"] else "")
    if text:
        out["summary"] = attempt("Summary", steps["summarize"], text, out["language"] or "en") or ""
    return out
