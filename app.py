import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from pipeline.analyze import analyze

load_dotenv()

TYPES = ["wav", "mp3", "m4a", "mp4", "mov", "webm"]


@st.cache_resource(show_spinner=False)
def model(name):
    """Models load on first use, once. Failures are not cached, so fixes apply on retry."""
    if name == "transcribe":
        from pipeline.transcribe import load
    elif name == "speakers":
        from pipeline.speakers import load_diarizer
        return load_diarizer(os.environ.get("HUGGINGFACE_TOKEN"))
    elif name == "emotion":
        from pipeline.emotion import load
    else:
        from pipeline.lipread import load
    return load()


def speakers(wav, segments):
    from pipeline.speakers import align, diarize
    return align(segments, diarize(wav, model("speakers")))


def transcribe(wav):
    from pipeline.transcribe import transcribe
    return transcribe(wav, model("transcribe"))


def emotion(wav, segments):
    from pipeline.emotion import tag
    return tag(wav, segments, model("emotion"))


def lips(path):
    from pipeline.lipread import read_lips
    return read_lips(path, model("lips"))


def summarize(text, language):
    from pipeline.summarize import summarize
    return summarize(text, language)


STEPS = {"transcribe": transcribe, "speakers": speakers, "emotion": emotion,
         "lips": lips, "summarize": summarize}


def run(data: bytes, suffix: str):
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "upload" + suffix)
        Path(path).write_bytes(data)
        return analyze(path, folder, STEPS)


def line(segment):
    mood = f" ({segment['emotion']})" if segment.get("emotion") else ""
    who = f"{segment['speaker']} " if segment.get("speaker") else ""
    return f"{who}[{segment['start']:.2f}-{segment['end']:.2f}]{mood}: {segment['text']}"


def go(page):
    st.session_state.page = page


st.set_page_config(page_title="Echolens", layout="wide")
st.markdown(f"<style>{Path(__file__).with_name('style.css').read_text()}</style>",
            unsafe_allow_html=True)

if st.session_state.get("page", "home") == "home":
    st.markdown('<div class="title">Echolens</div>', unsafe_allow_html=True)
    st.columns([1.75, 1, 1])[1].button("Start", on_click=go, args=("app",))
else:
    st.markdown('<h3 style="color:white;text-align:center">UPLOAD AUDIO OR VIDEO</h3>',
                unsafe_allow_html=True)
    uploaded = st.file_uploader("Audio, or a video with one face (lip reading, up to 30 s)",
                                type=TYPES)
    if uploaded:
        # Keep the result across reruns; uploading again retries.
        if st.session_state.get("done_id") != uploaded.file_id:
            try:
                with st.spinner("Processing. The first run downloads models and takes longer."):
                    st.session_state.result = run(uploaded.getvalue(),
                                                  Path(uploaded.name).suffix.lower())
                st.session_state.done_id = uploaded.file_id
            except ValueError as error:
                st.error(str(error))
        if st.session_state.get("done_id") == uploaded.file_id:
            result = st.session_state.result
            for note in result["notes"]:
                st.warning(note)
            if result["segments"]:
                st.success(f"Detected language: {result['language']}")
                st.markdown("### Transcript")
                st.text_area("Transcript", "\n".join(map(line, result["segments"])),
                             height=220, label_visibility="collapsed")
            if result["lips"]:
                st.markdown("### Lip-read text")
                st.text_area("Lip-read text", result["lips"], label_visibility="collapsed")
            if result["summary"]:
                st.markdown("### AI Generated Summary")
                st.text_area("Summary", result["summary"], height=200,
                             label_visibility="collapsed")
    st.button("Home", on_click=go, args=("home",))
