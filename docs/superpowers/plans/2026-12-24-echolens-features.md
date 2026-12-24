# Echolens Features Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Every README feature works in a local Streamlit app.

**Architecture:** `app.py` is UI only; one module per feature in `pipeline/`. Upstream lip-reading code is cloned into `vendor/` at a pinned commit and imported from there.

**Tech Stack:** Python 3.11, Streamlit, Faster Whisper, pyannote, Wav2Vec2, Ollama, Auto-AVSR, MediaPipe, FFmpeg, pytest.

**Spec:** `docs/superpowers/specs/2026-12-24-echolens-features-design.md`

## Global Constraints
- Apple M3, CPU inference. Python 3.11 in `.venv`.
- Whisper `small`; `pyannote/speaker-diarization-3.1`; `superb/wav2vec2-base-superb-er`; Ollama `mistral:latest`; `LRS3_V_WER19.1` + `lm_en_subword`.
- Lip-reading clips: at most 30 s. Emotion segments: at least 1 s.
- Not committed: `.env`, `.venv/`, `vendor/`, `models/`, `samples/`.
- Uploads go to a temporary directory under a fixed name, never their own filename.

## Review Focus
1. No token, or model terms not accepted: transcript still shown, unlabelled, with the reason (Task 3).
2. Ollama not running or model missing: other results stay, summary shows the reason (Task 5).
3. Video with no audio track: lip reading only, no crash (Task 2).
4. No face, or clip over 30 s: a message, not a traceback (Task 1).
5. Audio with no speech: "No speech found", summary and emotion skipped (Task 3).

---

### Task 1: Setup and lip-reading spike
**Files:** Create `requirements.txt`, `setup.sh`, `.gitignore`, `pipeline/__init__.py`, `pipeline/lipread.py`, `tests/test_lipread.py`

**Produces:** `lipread.load() -> InferencePipeline`; `lipread.read_lips(video_path: str, model) -> str`, raises `ValueError` with a user-facing message.

- [ ] `requirements.txt` pins: `torch==2.2.2 torchaudio==2.2.2 torchvision==0.17.2 numpy<2 av<13 mediapipe==0.10.14 opencv-python<4.11 scipy scikit-image hydra-core six sentencepiece faster-whisper==1.0.3 pyannote.audio==3.1.1 huggingface_hub<0.26 transformers==4.44.2 streamlit==1.40.2 python-dotenv gdown pytest`
- [ ] `setup.sh`: create `.venv` with `python3.11`, install requirements; clone `https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages` into `vendor/vsr` at `5e1405db0ae816509fb312f9a578724c2e0de0c7`; `gdown` Drive ids `1t8RHhzDTTvOQkLQhmK1LZGnXRRXOXGi6` (model) and `1g31HGxJnnOwYl17b70ObFQZ1TSnPvRQv` (language model); unzip into `vendor/vsr/benchmarks/LRS3/{models,language_models}/`. Inspect each zip listing before extracting.
- [ ] Failing tests (model not needed, pass a stub):
```python
def test_rejects_long_clip(long_video):          # 31 s ffmpeg testsrc
    with pytest.raises(ValueError, match="30 seconds"): read_lips(long_video, model=None)

def test_no_face(blank_video):                   # 2 s ffmpeg testsrc
    with pytest.raises(ValueError, match="No face"): read_lips(blank_video, load())
```
- [ ] Implement `read_lips`: check duration with ffprobe; re-encode to 25 fps with FFmpeg into a temp file (the model assumes 25 fps); call `InferencePipeline(config, detector="mediapipe", face_track=True, device="cpu")`; turn the detector's `AssertionError` into `ValueError("No face found in the video.")`. The config's model paths are relative to `vendor/vsr`, so resolve them to absolute in a temp config.
- [ ] `pytest tests/test_lipread.py` passes.
- [ ] Spike: run on `samples/face.mp4` (recorded by the user). Report text and run time. **If it cannot run, stop and ask.**
- [ ] Commit.

### Task 2: Media input
**Files:** Create `pipeline/media.py`, `tests/test_media.py`

**Produces:** `probe(path) -> dict(has_audio: bool, has_video: bool, duration: float)`; `to_wav(path, out_dir) -> str` (16 kHz mono).

- [ ] Failing tests, clips generated with FFmpeg: audio-only → `(True, False)`; silent video → `(False, True)`; video with sound → `(True, True)`; `to_wav` of a file named `audio.wav` succeeds and is 16000 Hz mono; a text file renamed `.mp4` raises `ValueError`. Cover art in mp3 is not video.
- [ ] Implement with `ffprobe -of json` and `subprocess`.
- [ ] Tests pass. Commit.

### Task 3: Transcription and speakers
**Files:** Create `pipeline/transcribe.py`, `pipeline/speakers.py`, `tests/test_transcribe.py`, `tests/test_speakers.py`

**Produces:** `transcribe(wav, model) -> (segments: list[{start,end,text}], language: str)`; `load_diarizer(token: str|None)` raises `ValueError`; `diarize(wav, pipeline) -> list[(start,end,speaker)]`; `align(segments, turns) -> segments + speaker`.

- [ ] Failing tests:
```python
def test_align_picks_largest_overlap():
    out = align([{"start":0,"end":4,"text":"hi"}], [(0,1,"A"),(1,4,"B")])
    assert out[0]["speaker"] == "B"

def test_align_no_turns():
    assert align([{"start":0,"end":1,"text":"hi"}], [])[0]["speaker"] == "Unknown"

def test_missing_token():
    with pytest.raises(ValueError, match="HUGGINGFACE_TOKEN"): load_diarizer(None)
```
  plus: a `say "hello world"` clip transcribes to text containing "hello" with language `en`; 2 s of silence gives `[]` (`vad_filter=True`).
- [ ] Implement; `from_pretrained` returns `None` when terms are not accepted, so raise `ValueError` naming both model pages.
- [ ] Tests pass. Commit.

### Task 4: Emotion
**Files:** Create `pipeline/emotion.py`, `tests/test_emotion.py`

**Produces:** `load()`; `tag(wav, segments, model) -> segments + emotion: str|None`.

- [ ] Failing tests: a 0.5 s segment gets `None`; a 2 s segment gets one of `happy angry sad neutral`.
- [ ] Implement by slicing the 16 kHz waveform per segment. Tests pass. Commit.

### Task 5: Summary
**Files:** Create `pipeline/summarize.py`, `tests/test_summarize.py`; delete `summarize.py`

**Produces:** `summarize(text: str, language: str = "en") -> str`, raises `RuntimeError` with a user-facing message.

- [ ] Failing tests (monkeypatch `urllib.request.urlopen`): the request uses model `mistral:latest`, `stream: false`, and names the language; `URLError` raises `RuntimeError` matching "Ollama"; empty text raises without any request.
- [ ] Implement against `http://localhost:11434/api/generate` with stdlib `urllib`, keeping the existing prompt (3 bullets, 1 next step). Tests pass. Commit.

### Task 6: App and README
**Files:** Create `app.py`, `tests/test_app.py`; modify `README.md`; delete `streamlit_echo.py`

**Consumes:** all interfaces above.

- [ ] Failing test with `streamlit.testing.v1.AppTest`: home page shows the Start button and no file uploader; after clicking, one uploader accepting wav, mp3, m4a, mp4, mov, webm.
- [ ] Implement: keep the home page and CSS; cache models with `st.cache_resource`; run only the steps the input type allows; each step's `ValueError`/`RuntimeError` is shown with `st.warning` and the rest continue.
- [ ] README: setup steps, token and terms, what each feature does, "99 languages", lip reading is Auto-AVSR (not CNN/LSTM), English only, non-commercial.
- [ ] All tests pass; run the app and check one audio, one video and one silent video in the browser. Commit.
