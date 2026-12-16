import importlib.util
import io
import sys
import types
from pathlib import Path

import pytest

from src.preprocess import clean_text

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def client():
    spec = importlib.util.spec_from_file_location("flask_app_module", ROOT / "app" / "app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.app.config["TESTING"] = True
    return mod.app.test_client()


def test_clean_text_keeps_emoji_meaning():
    assert "love" in clean_text("loved it 😍").split()
    assert "terrible" in clean_text("broke in a day 😡").split()


def test_emoji_only_review_is_usable(client):
    res = client.post("/predict", json={"review": "😍😍"})
    assert res.status_code == 200
    assert res.get_json()["sentiment"] == "positive"


def test_text_plus_emoji_single_review(client):
    res = client.post("/predict", json={"review": "Great sound 😍"})
    assert res.status_code == 200


def test_csv_with_emoji_rows(client):
    data = "review\nI love it 😍\nbroke after a day 😡\n😍\n".encode("utf-8")
    res = client.post("/batch/analyze",
                      data={"file": (io.BytesIO(data), "reviews.csv")},
                      content_type="multipart/form-data")
    body = res.get_json()
    assert res.status_code == 200
    assert body["total"] == 3
    assert body["skipped"] == 0


def _fake_whisper(monkeypatch, text):
    fake = types.ModuleType("src.audio_processor")
    fake.transcribe = lambda path: text
    monkeypatch.setitem(sys.modules, "src.audio_processor", fake)


def test_media_route_with_mocked_transcription(client, monkeypatch):
    _fake_whisper(monkeypatch, "I absolutely love this product, it works perfectly")
    res = client.post("/predict_media",
                      data={"file": (io.BytesIO(b"fake"), "clip.mp3")},
                      content_type="multipart/form-data")
    body = res.get_json()
    assert res.status_code == 200
    assert body["sentiment"] == "positive"
    assert "love" in body["transcript"]


def test_media_rejects_bad_extension(client):
    res = client.post("/predict_media",
                      data={"file": (io.BytesIO(b"x"), "notes.txt")},
                      content_type="multipart/form-data")
    assert res.status_code == 400


def test_media_no_speech(client, monkeypatch):
    _fake_whisper(monkeypatch, "")
    res = client.post("/predict_media",
                      data={"file": (io.BytesIO(b"fake"), "clip.wav")},
                      content_type="multipart/form-data")
    assert res.status_code == 400