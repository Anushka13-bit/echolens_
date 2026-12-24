# Echolens live: camera and microphone, React interface

Approved in chat. Replaces the upload flow and Streamlit from `2026-12-24-echolens-features-design.md`.

## What the user does
Press Start, allow camera and microphone, and talk. Each line (person, emotion, time, text) appears after a pause. Stop writes a summary. "Read lips" records a short clip from the camera and shows the lip-read text.

## Approaches
- FastAPI + React (chosen by the user), built with Vite.
- FastAPI + plain HTML: fewer tools. Streamlit WebRTC: limited interface.

## Shape
- `server.py`: serves the built interface, `/ws` (16 kHz mono 16-bit audio in, JSON out) and `/lips` (video clip in, text out).
- `pipeline/live.py`: cuts the audio stream into utterances at pauses.
- `pipeline/speakers.py`: matches voice prints, no token. One person per utterance.
- `web/`: React app.
- Removed: `app.py`, `style.css`, `pipeline/analyze.py`, Streamlit, pyannote's gated diarization pipeline.

## Rules
- Nothing is saved. The server listens on localhost only and refuses other origins.
- No camera: audio still works. A failed step shows a note and the rest continue.

## Non-goals
Saved sessions, export, accounts, face detection, live lip reading.
