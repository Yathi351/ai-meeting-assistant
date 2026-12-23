
import streamlit as st
import logging
import time
from faster_whisper import WhisperModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Load Whisper model only once
@st.cache_resource(show_spinner=False)
def load_whisper_model():

    logger.info("Loading Whisper base model...")

    start_time = time.time()

    model = WhisperModel(
        "base",
        device="cpu",
        compute_type="int8"
    )

    logger.info(
        "Whisper model loaded in %.2f seconds",
        time.time() - start_time
    )

    return model


# Convert audio into text
def convert_audio_to_text(audio_path):

    logger.info("Starting audio transcription: %s", audio_path)

    start_time = time.time()

    model = load_whisper_model()

    segments, info = model.transcribe(
        audio_path,
        beam_size=1,
        vad_filter=True
    )

    transcript_parts = []

    for segment in segments:
        transcript_parts.append(segment.text)
        logger.info("Transcribed audio segment")

    transcript = " ".join(transcript_parts).strip()

    logger.info(
        "Transcription completed in %.2f seconds",
        time.time() - start_time
    )

    if not transcript:
        logger.warning("No speech detected in audio")

    return transcript
