
from faster_whisper import WhisperModel

def convert_audio_to_text(audio_path):

    model = WhisperModel(
        "small",
        device="cpu",
        compute_type="int8"
    )

    segments, info = model.transcribe(
        audio_path,
        beam_size=5
    )

    transcript = []

    for segment in segments:
        transcript.append(segment.text)

    return " ".join(transcript)
