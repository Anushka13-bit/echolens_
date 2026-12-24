# Echolens: make every README feature work

## Intent
Turn the prototype into a working local app where every README claim is true.
Assumed purpose: portfolio or college project (not commercial).

## What the user does
Upload an audio file (wav, mp3, m4a) or a video (mp4, mov, webm), then see:

| Result | Audio | Video with sound | Silent video |
|---|---|---|---|
| Transcript with speaker labels, detected language | yes | yes | no |
| Emotion per speaker segment | yes | yes | no |
| Summary | yes | yes | yes, of the lip-read text |
| Lip-read text | no | yes | yes |

## Features
- **Transcription:** Faster Whisper `small`, 99 languages.
- **Speakers:** pyannote `speaker-diarization-3.1`. Needs `HUGGINGFACE_TOKEN` and accepted model terms. Without them, show the transcript unlabelled and say why.
- **Emotion:** `superb/wav2vec2-base-superb-er` (happy, angry, sad, neutral), per segment. Segments under 1 s are skipped. English-trained.
- **Summary:** `mistral:latest` through Ollama, in the transcript's language (best effort). If Ollama is not running, say so and keep the other results.
- **Lip reading:** pretrained `LRS3_V_WER19.1` visual model and `lm_en_subword` language model from `mpc001/Visual_Speech_Recognition_for_Multiple_Languages`, MediaPipe face detector. English, one visible speaker, short clips (limit 30 s). No face found: say so.

## Non-goals
Live transcription, training a model, hosting or deployment, commercial use.

## Constraints
- Apple M3, 16 GB RAM, 17 GB free disk. CPU inference unless a device is shown to work.
- Python 3.11. Pin versions: the lip-reading code uses MediaPipe's legacy `solutions` API and `torchvision.io.read_video`.
- Lip-reading code and weights are non-commercial. The README must say so.
- Weights (about 1.1 GB) come from the Google Drive links in the official repo. They are not committed.

## Approaches to lip reading
- **A. Pretrained Auto-AVSR (chosen by the user):** reads ordinary English. Non-commercial, not CNN/LSTM.
- **B. Train a CNN/LSTM:** own model, fixed small vocabulary, long training.
- **C. Both:** most work.

## Shape
- `app.py`: Streamlit UI only. `pipeline/`: one module per feature, each usable without the UI.
- The upstream lip-reading code is fetched by a setup script at a pinned commit, not copied into this repo.
- Models load once (`st.cache_resource`). Uploads go to a temporary directory, never to their own filename.
- The live camera page and edge filter are removed. The home page and styling stay.
- `summarize.py` becomes the summary module.
- `requirements.txt` and a README that matches the app.

## Checks
One test per feature module on a short sample clip; alignment and input-type logic tested without models.
First step is a spike: run the lip-reading model on one clip on this Mac. If it cannot run, stop and ask.
