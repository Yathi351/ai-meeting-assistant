
import os
import time
import logging
import streamlit as st

from faster_whisper import WhisperModel

# Configure logging
logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)


# -----------------------------------------
# Load Whisper Model Only Once
# -----------------------------------------

@st.cache_resource(show_spinner=False)
def load_whisper_model():

    logger.info("Starting Whisper model initialization...")

    start_time = time.time()

    try:

        # Hugging Face token is optional for public models.
        hf_token = os.getenv("HF_TOKEN")

        if hf_token:
            logger.info("Hugging Face authentication token detected.")
        else:
            logger.info("Using public Hugging Face model access.")

        model = WhisperModel(
            "base",
            device="cpu",
            compute_type="int8",
            cpu_threads=2,
            num_workers=1
        )

        elapsed_time = time.time() - start_time

        logger.info(
            "Whisper model loaded successfully in %.2f seconds",
            elapsed_time
        )

        return model

    except Exception:

        logger.exception("Whisper model initialization failed")

        raise


# -----------------------------------------
# Convert Audio into Text
# -----------------------------------------

def convert_audio_to_text(audio_path):

    logger.info("Starting audio transcription: %s", audio_path)

    start_time = time.time()

    try:

        if not os.path.exists(audio_path):
            raise FileNotFoundError(
                f"Audio file not found: {audio_path}"
            )

        if os.path.getsize(audio_path) == 0:
            raise ValueError("Uploaded audio file is empty.")

        # Load cached Whisper model
        model = load_whisper_model()

        logger.info("Whisper model ready. Starting transcription...")

        # Start transcription
        segments, info = model.transcribe(
            audio_path,
            beam_size=1,
            vad_filter=True,
            condition_on_previous_text=False
        )

        transcript_parts = []

        # Process transcription segments
        for segment in segments:

            text = segment.text.strip()

            if text:
                transcript_parts.append(text)

                logger.info(
                    "Transcribed segment: %.2f - %.2f",
                    segment.start,
                    segment.end
                )

        # Combine all segments
        transcript = " ".join(transcript_parts).strip()

        elapsed_time = time.time() - start_time

        logger.info(
            "Detected language: %s",
            info.language
        )

        logger.info(
            "Transcription completed in %.2f seconds",
            elapsed_time
        )

        if not transcript:
            logger.warning("No speech detected in audio.")

            return ""

        logger.info("Transcript generated successfully.")

        return transcript

    except Exception:

        logger.exception("Audio transcription failed")

        raise
