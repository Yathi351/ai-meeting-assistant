
import streamlit as st
import logging
from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)


@st.cache_resource(show_spinner=False)
def load_whisper_model():

    logger.info("Loading Whisper tiny model...")

    model = WhisperModel(
        "tiny",
        device="cpu",
        compute_type="int8",
        cpu_threads=1,
        num_workers=1
    )

    logger.info("Whisper tiny model loaded successfully!")

    return model


def convert_audio_to_text(audio_path):

    logger.info("Starting audio transcription: %s", audio_path)

    model = load_whisper_model()

    logger.info("Starting audio processing...")

    segments, info = model.transcribe(
        audio_path,
        beam_size=1,
        vad_filter=True
    )

    transcript_parts = []

    for segment in segments:
        text = segment.text.strip()

        if text:
            transcript_parts.append(text)
            logger.info("Transcribed audio up to %.1f seconds", segment.end)

    transcript = " ".join(transcript_parts).strip()

    if not transcript:
        logger.warning("No speech detected.")

    logger.info("Transcription completed successfully.")

    return transcript
