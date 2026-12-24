# Echolens

Turn on your camera and microphone, talk, and see who said what and how they sounded. When you stop, you get a summary. Everything runs on your own machine and nothing is saved.

## Features

| Feature | How | Limits |
|---|---|---|
| Live transcript | Faster Whisper `small`, 99 languages | Each line appears after a short pause |
| Who is speaking | Voice matching with `pyannote/wespeaker-voxceleb-resnet34-LM`, no token needed | People talking at once count as one; similar voices can be mixed up |
| Emotion per line | `superb/wav2vec2-base-superb-er` | happy, angry, sad, neutral; trained on English; lines of 1 second or more |
| Summary | `mistral:latest` (7B Instruct) through Ollama | About 8,000 words at most; a long transcript can take several minutes |
| Lip reading | Auto-AVSR (pretrained) with MediaPipe face detection | Reads 8 seconds when you press the button; English, one face; expect mistakes |

Echolens works without a camera, except for lip reading.

## Setup

Needs Python 3.11, Node 20.19 or later, FFmpeg and [Ollama](https://ollama.com). Tested only on Apple Silicon macOS.

```bash
sh setup.sh
```

```bash
ollama pull mistral
```

## Run

```bash
.venv/bin/python server.py
```

Open http://localhost:8599 in Chrome and press Start. Only this computer can open it.

To work on the interface, keep the server running and start `npm run dev` in `web/`.

## Test

```bash
.venv/bin/pytest
```

The speech tests use the macOS `say` command.

## Licence note

The lip-reading code and weights come from [Visual Speech Recognition for Multiple Languages](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages) and may be used for **non-commercial purposes only**.
