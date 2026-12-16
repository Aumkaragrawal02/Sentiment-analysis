import os
import subprocess
import tempfile
import wave

GROQ_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
GROQ_MODEL = os.environ.get("GROQ_STT_MODEL", "whisper-large-v3-turbo")
API_EXTS = {".flac", ".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".ogg", ".wav", ".webm"}

_model = None


class TranscriptionUnavailable(RuntimeError):
    """Raised when no transcription backend can handle the request."""


def _local_installed() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except ImportError:
        return False


def _backend() -> str:
    forced = os.environ.get("TRANSCRIBE_BACKEND", "").lower()
    if forced in ("local", "api"):
        return forced
    return "local" if _local_installed() else "api"


# ---------- local Whisper (your PC) ----------

def _get_model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel
        _model = WhisperModel("tiny", device="cpu", compute_type="int8")
    return _model


def extract_audio(input_path: str) -> str:
    """Convert any audio/video file to 16 kHz mono WAV. Returns the WAV path."""
    import imageio_ffmpeg

    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input file not found: {os.path.abspath(input_path)}")

    out = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    result = subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", input_path,
         "-vn", "-ac", "1", "-ar", "16000", out],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        os.remove(out)
        raise RuntimeError(f"ffmpeg failed:\n{result.stderr[-1000:]}")
    return out


def _load_wav(path: str):
    """Read a 16 kHz mono 16-bit WAV as float32 samples (avoids PyAV)."""
    import numpy as np
    with wave.open(path, "rb") as wf:
        frames = wf.readframes(wf.getnframes())
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


def _transcribe_local(input_path: str) -> str:
    wav = extract_audio(input_path)
    try:
        segments, _ = _get_model().transcribe(_load_wav(wav))
        return " ".join(s.text.strip() for s in segments)
    finally:
        os.remove(wav)


# ---------- hosted Whisper (Render) ----------

def _transcribe_api(input_path: str) -> str:
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise TranscriptionUnavailable("Audio and video analysis is not available on this server.")

    ext = os.path.splitext(input_path)[1].lower()
    if ext not in API_EXTS:
        raise TranscriptionUnavailable(
            "This file type is not supported on the online version. "
            "Please use mp3, wav, m4a, mp4 or webm.")

    import requests
    with open(input_path, "rb") as f:
        resp = requests.post(
            GROQ_URL,
            headers={"Authorization": f"Bearer {key}"},
            files={"file": (os.path.basename(input_path), f)},
            data={"model": GROQ_MODEL, "response_format": "json"},
            timeout=90,
        )
    resp.raise_for_status()
    return resp.json().get("text", "")


def transcribe(input_path: str) -> str:
    if _backend() == "local":
        return _transcribe_local(input_path)
    return _transcribe_api(input_path)