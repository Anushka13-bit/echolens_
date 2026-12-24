# Echolens

Upload a recording or a video and get a transcript, speaker labels, emotions, a summary and, for videos, lip-read text. Everything runs on your own machine.

## Features

| Feature | How | Limits |
|---|---|---|
| Transcription (wav, mp3, m4a, mp4, mov, webm) | Faster Whisper `small`, 99 languages | |
| Speaker diarization | pyannote `speaker-diarization-3.1` | Needs a Hugging Face token |
| Emotion per segment | `superb/wav2vec2-base-superb-er` | happy, angry, sad, neutral; trained on English; segments of 1 s or more |
| Summary | `mistral:latest` (7B Instruct) through Ollama | About 8,000 words at most; a long transcript can take several minutes |
| Lip reading | Auto-AVSR (pretrained) with MediaPipe face detection | English, one face, up to 30 s; expect mistakes |

A silent video gives lip-read text and its summary only.

## Setup

Needs Python 3.11, FFmpeg and [Ollama](https://ollama.com). Tested only on Apple Silicon macOS.

```bash
sh setup.sh
```

```bash
ollama pull mistral
```

For speaker labels, accept the terms of [speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) and [segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0), then create `.env`:

```
HUGGINGFACE_TOKEN=your_token
```

## Run

```bash
.venv/bin/streamlit run app.py
```

## Test

```bash
.venv/bin/pytest
```

The speech tests use the macOS `say` command.

## Licence note

The lip-reading code and weights come from [Visual Speech Recognition for Multiple Languages](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages) and may be used for **non-commercial purposes only**.
