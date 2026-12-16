import os
import subprocess
import tempfile
import wave

import imageio_ffmpeg
import numpy as np
from faster_whisper import WhisperModel

_model = None


def _get_model():
    global _model
    if _model is None:  # lazy-load so app startup stays fast
        _model = WhisperModel("tiny", device="cpu", compute_type="int8")
    return _model


def extract_audio(input_path: str) -> str:
    """Convert any audio/video file to 16 kHz mono WAV. Returns the WAV path."""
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


def _load_wav(path: str) -> np.ndarray:
    """Read a 16 kHz mono 16-bit WAV as float32 samples (avoids PyAV)."""
    with wave.open(path, "rb") as wf:
        frames = wf.readframes(wf.getnframes())
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


def transcribe(input_path: str) -> str:
    wav = extract_audio(input_path)
    try:
        audio = _load_wav(wav)
        segments, _ = _get_model().transcribe(audio)
        return " ".join(s.text.strip() for s in segments)
    finally:
        os.remove(wav)