import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, AudioProcessorBase, WebRtcMode

import cv2
import os
import ffmpeg
import torch
from faster_whisper import WhisperModel
from pyannote.audio import Pipeline
from pyannote.core import Segment, Annotation
from av import VideoFrame

from streamlit_webrtc import AudioProcessorBase
import numpy as np
import threading
from av import AudioFrame

import threading
audio_lock = threading.Lock()
audio_buffer = []  # global buffer to store audio frames
from dotenv import load_dotenv
load_dotenv()  # loads .env variables

hf_token = os.environ.get("HUGGINGFACE_TOKEN")


# Emotion detection imports
from transformers import Wav2Vec2FeatureExtractor, AutoModelForAudioClassification
import torchaudio
from pydub import AudioSegment

# Summarization imports
import subprocess
import re

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(page_title="Echolens", layout="wide")

# -------------------------------
# Custom CSS
# -------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playball&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Roboto:wght@400;700&display=swap');

.stApp { background: linear-gradient(to bottom, #000C1C, #003682); }

@keyframes fadeInPulse { 
    0% { opacity: 0; text-shadow: none; } 
    50% { opacity: 1; text-shadow: 0 0 25px #ffffff,0 0 50px #c49a6c,0 0 75px #6a8d9d;} 
    100% {opacity:1;text-shadow:0 0 10px #ffffff,0 0 20px #c49a6c,0 0 30px #6a8d9d;} 
}
@keyframes fallFromTop {
    0% {
        transform: translateY(-100vh); /* start completely above the viewport */
        opacity: 0;
    }
    50% {
        opacity: 0.8;
    }
    100% {
        transform: translateY(0); /* final position */
        opacity: 1;
    }
}
            
.title { 
    font-size: 12vw; 
    font-family: 'Playball', cursive; 
    color: white; 
    margin-top:10vh; 
    margin-bottom:5vh; 
    animation:fallFromTop 1.5s ease-out forwards, fadeInPulse 3s ease-in-out forwards; 
    text-align: center;
}

.subtitle {
    font-family: 'Roboto', sans-serif;
    font-size: 1.8vw;
    color: #F2F8F9;
    text-align: center;
    margin-bottom: 5vh;
    text-shadow: 0 0 10px rgba(255,255,255,0.3);
}            

.stButton > button { 
    background-color:#F2F8F9; 
    color:black; 
    border-radius:12px; 
    padding:12px 36px; 
    font-size:22px; 
    border:none; 
    margin-top:-20px; 
}

.stButton > button:hover { 
    background-color:#3EA2FF; 
    color:white; 
}

.lip-reading-toggle label { 
    color:white !important; 
}

.main-container {
    max-width: 1200px;
    margin: 0 auto;
    padding-top: 10px; 
    padding-right: 20px;
    padding-bottom: 20px;
    padding-left: 20px;
}

/* Apply uniform font to all text within the app */
body, .stText, .stMarkdown, .stTextArea textarea, .stTextInput > div > div > input, .stFileUploader > div > div, .stInfo > div > p, .stSuccess > div > p {
    font-family: 'Roboto', sans-serif !important;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------
# Initialize session state
# -------------------------------
if "page" not in st.session_state:
    st.session_state.page = "home"

# -------------------------------
# Video Processor
# -------------------------------
class VideoProcessor(VideoProcessorBase):
    def recv(self, frame: VideoFrame) -> VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        if st.session_state.get("lip_reading_enabled", False):
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            img = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        return VideoFrame.from_ndarray(img, format="bgr24")
    
# -------------------------------
# Audio Processor for Real-time Capture
# -------------------------------
class AudioProcessor(AudioProcessorBase):
    def __init__(self):  # Fixed: was _init_
        super().__init__()
        self.sample_rate = 16000
        
    def recv(self, frame: AudioFrame) -> AudioFrame:
        global audio_buffer
        
        try:
            # Convert frame to numpy array - handle different formats
            audio_data = frame.to_ndarray()
            
            # Handle different audio formats
            if audio_data.dtype == np.int16:
                audio_data = audio_data.astype(np.float32) / 32768.0
            elif audio_data.dtype == np.int32:
                audio_data = audio_data.astype(np.float32) / 2147483648.0
            elif audio_data.dtype != np.float32:
                audio_data = audio_data.astype(np.float32)
            
            # Ensure mono audio - handle both (samples,) and (samples, channels) shapes
            if len(audio_data.shape) > 1:
                if audio_data.shape[1] > 1:  # Multiple channels
                    audio_data = np.mean(audio_data, axis=1)
                else:
                    audio_data = audio_data.flatten()
            
            # Resample if necessary (basic resampling)
            target_rate = 16000
            if hasattr(frame, 'sample_rate') and frame.sample_rate != target_rate:
                # Simple resampling - for production use librosa.resample
                ratio = target_rate / frame.sample_rate
                new_length = int(len(audio_data) * ratio)
                audio_data = np.interp(
                    np.linspace(0, len(audio_data), new_length),
                    np.arange(len(audio_data)),
                    audio_data
                )
            
            # Store audio data thread-safely
            with audio_lock:
                audio_buffer.extend(audio_data.flatten())
                
                # Keep buffer size manageable (15 seconds at 16kHz)
                max_buffer_size = 240000
                if len(audio_buffer) > max_buffer_size:
                    audio_buffer = audio_buffer[-max_buffer_size:]
            
        except Exception as e:
            # Log error but don't break the stream
            print(f"Audio processing error: {e}")
        
        return frame


# -------------------------------
# Backend Functions
# -------------------------------
def convert_to_wav(uploaded_file):
    input_file = uploaded_file.name
    with open(input_file, "wb") as f:
        f.write(uploaded_file.getbuffer())
    output_file = "audio.wav"
    ffmpeg.input(input_file).output(output_file, format="wav", acodec='pcm_s16le', ac=1, ar='16000').run(overwrite_output=True)
    return output_file

def transcribe_audio(wav_file, model_size="small"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = WhisperModel(model_size, device=device)
    segments, info = model.transcribe(wav_file, beam_size=5)
    transcript_segments = [{"start": float(seg.start), "end": float(seg.end), "text": seg.text.strip()} for seg in segments]
    return transcript_segments, info.language

def diarize_audio(wav_file, hf_token, min_segment_duration=0.5):
    os.environ["HUGGINGFACE_TOKEN"] = hf_token
    diar_pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=hf_token)
    diarization = diar_pipeline(wav_file)
    cleaned_diarization = Annotation(uri="uri")
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        if turn.duration >= min_segment_duration:
            cleaned_diarization[turn] = speaker
    return cleaned_diarization

def align_transcript_with_speakers(transcript_segments, diarization):
    aligned_transcript = []
    for t in transcript_segments:
        seg = Segment(t["start"], t["end"])
        best_overlap = 0.0
        best_speaker = "Unknown"
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            intersection = seg & turn
            if intersection is not None and intersection.duration > best_overlap:
                best_overlap = intersection.duration
                best_speaker = speaker
        aligned_transcript.append({"start": t["start"], "end": t["end"], "speaker": best_speaker, "text": t["text"]})
    return aligned_transcript

# -------------------------------
# Emotion Detection
# -------------------------------
def detect_emotion(wav_file):
    waveform, sr = torchaudio.load(wav_file)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != 16000:
        waveform = torchaudio.transforms.Resample(sr, 16000)(waveform)
        sr = 16000
    waveform = waveform.squeeze().numpy()
    model_name = "superb/wav2vec2-base-superb-er"
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name, cache_dir="./models")
    model = AutoModelForAudioClassification.from_pretrained(model_name, cache_dir="./models")
    inputs = feature_extractor(waveform, sampling_rate=sr, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    predicted_id = logits.argmax(-1).item()
    raw_label = model.config.id2label[predicted_id]
    label_map = {'hap':'happy','ang':'angry','sad':'sad','neu':'neutral','fea':'fear','sur':'surprise'}
    full_label = label_map.get(raw_label.lower(), raw_label.lower())
    emoji_map = {'happy':'😄','angry':'😡','sad':'😢','neutral':'😐','fear':'😨','surprise':'😲'}
    emoji = emoji_map.get(full_label, '❓')
    return full_label, emoji

# -------------------------------
# Summarization with Codellama
# -------------------------------
def extract_text_from_output(response: str) -> str:
    code_blocks = re.findall(r"⁠  (?:[a-zA-Z]+)?\n([\s\S]*?)  ⁠", response)
    if code_blocks:
        return code_blocks[0].strip()
    return response.strip()

def summarize_text_with_codellama(text: str) -> str:
    if not text.strip():
        return "⚠ No text to summarize."
    prompt = f"""Please summarize the following conversation in:
•⁠  ⁠3 concise bullet points
•⁠  ⁠1 actionable next step

Conversation:
{text}

Output only the text, no markdown or code blocks.
"""
    try:
        result = subprocess.run(
            ["ollama", "run", "codellama:7b-instruct"],
            input=prompt,
            capture_output=True,
            text=True,
            timeout=120
        )
        response = result.stdout.strip()
        summary = extract_text_from_output(response)
        return summary
    except subprocess.TimeoutExpired:
        return "❌ Error: Model timed out."
    except Exception as e:
        return f"❌ Error: {e}"

# -------------------------------
# Page Logic
# -------------------------------
if st.session_state.page == "home":
    st.markdown('<div class="title">Echolens</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1.75,1,1])
    with col2:
        if st.button("Start"):
            st.session_state.page = "main_app"
            st.rerun()

elif st.session_state.page == "main_app":
    # Wrap the main app content in a new container for centering
    st.markdown('<div class="main-container">', unsafe_allow_html=True)

    # Camera feed and audio uploader are now stacked vertically
    st.markdown('<h3 style="color: white;text-align:center">CAMERA FEED</h3>', unsafe_allow_html=True)
    # Replace your original webrtc_streamer call in the "main_app" section with this:

webrtc_ctx = webrtc_streamer(
    key="echolens-stream",
    mode=WebRtcMode.SENDRECV,  # Real-time send & receive
    video_processor_factory=VideoProcessor,
    audio_processor_factory=AudioProcessor,
    media_stream_constraints={
        "video": {"width": 640, "height": 480},
        "audio": {"sampleRate": 16000, "channelCount": 1, "echoCancellation": False, "noiseSuppression": False}
    },
    async_processing=True,
    rtc_configuration={
        "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
    }
)

st.markdown('<div class="lip-reading-toggle">', unsafe_allow_html=True)
st.toggle("Enable Lip Reading Mode")
st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<h3 style="color: white;text-align:center">UPLOAD AUDIO</h3>', unsafe_allow_html=True)
uploaded_file = st.file_uploader("Choose an audio file", type=["wav","mp3","m4a"])
    
    # Audio processing logic
if uploaded_file:
        st.info("Processing audio, please wait...")
        wav_file = convert_to_wav(uploaded_file)

        # Transcription + Diarization
        transcript_segments, language = transcribe_audio(wav_file)

        diarization = diarize_audio(wav_file, hf_token)
        aligned_transcript = align_transcript_with_speakers(transcript_segments, diarization)
        st.success(f"Detected language: {language}")

        # Emotion detection
        emotion_label, emoji = detect_emotion(wav_file)
        
        # ---
        # Display aligned transcript in a text area
        transcript_text = ""
        for line in aligned_transcript:
            transcript_text += f"{line['speaker']} [{line['start']:.2f}-{line['end']:.2f}]: {line['text']}\n"
        
        st.markdown("### Aligned Transcript")
        st.text_area("", value=transcript_text, height=150)

        # ---
        # Display emotion in a text area
        st.markdown("### Detected Emotion")
        st.text_area("", value=f"{emotion_label} {emoji}", height=40)

        # ---
        # Summarization
        full_text = " ".join([line["text"] for line in aligned_transcript])
        summary = summarize_text_with_codellama(full_text)
        
        # Display summary in a text area
        st.markdown("### AI Generated Summary")
        st.text_area("", value=summary, height=170, key="summary_box")

    # ---
    # Home button at the bottom right of the page
st.markdown("<br><br>", unsafe_allow_html=True) 
_, col_btn_right = st.columns([10, 1]) 
with col_btn_right:
        if st.button("Home"):
            st.session_state.page = "home"
            st.rerun()

    # Close the new container div
st.markdown('</div>', unsafe_allow_html=True)